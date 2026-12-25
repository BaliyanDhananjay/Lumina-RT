"""LuminaRT training (blueprint Phase 3): recurrent Noise2Noise training, validated against 512-SPP references.

Run from the project root (every option: --help):
    RT\\Scripts\\python.exe src\\train.py                   # the 60-epoch schedule of configs/default.yaml
    RT\\Scripts\\python.exe src\\train.py --epochs 1        # throwaway 1-epoch smoke test: a 1-epoch schedule of its own,
                                                          # so --resume refuses to continue it as a 60-epoch run
    RT\\Scripts\\python.exe src\\train.py --stop-after 1    # run only the first epoch of the 60-epoch schedule (resumable)
    RT\\Scripts\\python.exe src\\train.py --resume          # continue from checkpoints/last.pt
    RT\\Scripts\\python.exe src\\train.py --finetune-from checkpoints\\last.pt --tag unbiased
                                                          # 15-epoch unbiased fine-tune (config: finetune.unbiased); writes
                                                          # checkpoints\\best_unbiased.pt, last_unbiased.pt, runs\\luminart_unbiased\\
                                                          # and never touches best.pt / last.pt
    RT\\Scripts\\python.exe src\\train.py --tag v2_locked  # the shipped v2 recipe (config: finetune.v2_locked, starts from
                                                          # best_unbiased.pt): relative-L2 with a higher floor, gradient
                                                          # accumulation (effective batch 16), edge-aware smoothness prior;
                                                          # writes best_v2_locked.pt / last_v2_locked.pt / runs\\luminart_v2_locked\\
    (--profile NAME applies a finetune.NAME profile to a run with another --tag, e.g. --tag v2_check --profile v2_locked --epochs 1)
    tensorboard --logdir runs

A run never writes over another run's files: a fresh run refuses to start while its best / last checkpoint exists
(--overwrite to start over), and --resume refuses a checkpoint whose tag or training recipe differs from the command line.

Training step (B sequences x 8 frames; the seedA and seedB sequences are stacked on the batch axis, 2B samples):
  * frame 0 starts the recurrence with history = its own demodulated noisy frame and mask 0; every later frame gets the
    previous prediction motion-warped onto it (warping.warp) plus the disocclusion mask;
  * truncated BPTT: the backward pass runs once per `tbptt_steps` frames and the history is detached at every chunk
    start, so only one chunk's graph is alive at a time;
  * loss = losses.LuminaLoss: cross-seed log-L1 (seedA -> seedB and seedB -> seedA) + edge-aware gradient + masked
    temporal (+ the relative-L2 term on re-modulated linear radiance in the unbiased fine-tune: log-L1 alone converges to the
    median of the skewed 1-SPP samples, i.e. too dark). Radiance / edge terms are averaged over the T frames, the temporal
    term over the T - 1 frames that have a predecessor. The warped history is not detached inside a chunk, so the temporal
    term also pulls the previous frame's prediction towards the current one (except across a chunk boundary);
  * fp16 autocast + GradScaler, global gradient-norm clipping (default 1.0), AdamW, cosine annealing over `epochs`.

Validation (every epoch: the 20 full-resolution validation sequences, both seeds, every frame that has a 512-SPP
reference) scores three variants against that reference:
    noisy    the raw 1-SPP input
    spatial  LuminaRT with the history disabled: history = the frame's own noisy input and mask 0, i.e. exactly the
             t = 0 input the network is trained on (a zeroed history would be an input it never sees)
    full     LuminaRT with temporal reprojection
Every image goes through the same display transform before PSNR / SSIM: one exposure per reference frame (0.18 over the
geometric-mean luminance of the REFERENCE, shared by all variants) -> ACES filmic (Narkowicz fit) -> sRGB OETF. There is
no per-variant gain matching, so a brightness bias is penalised and reported (`bias` = signed mean display error).
`best.pt` is the epoch with the highest mean PSNR of the full variant over all frames and both seeds.
"""
import argparse
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from dataset import LuminaDataset, remodulate  # noqa: E402
from losses import DEFAULT_WEIGHTS, OPTIONAL_WEIGHTS, LuminaLoss  # noqa: E402
from model import LuminaRTNet, count_parameters  # noqa: E402
from warping import disocclusion_mask, warp  # noqa: E402

LOSS_KEYS = ("total", "radiance_l1", "radiance_rel_l2", "edge_gradient", "edge_smooth", "temporal")
VARIANTS = ("noisy", "spatial", "full")

MID_GREY = 0.18
LUMA = (0.2126, 0.7152, 0.0722)        # Rec.709 / sRGB primaries
ACES = (2.51, 0.03, 2.43, 0.59, 0.14)  # Narkowicz's fit of the ACES filmic curve
ERR_MAX = 0.25                         # display-space |error| mapped to the top of the heat map
GRID_TITLES = ("1-SPP Noisy", "LuminaRT Denoised", "512-SPP Reference", "Abs Error Heatmap")
# 6th-degree polynomial fit of matplotlib's inferno colormap (c0 .. c6, one RGB row each; max error ~0.03)
INFERNO = ((0.0002189403691192265, 0.001651004631001012, -0.01948089843709184),
           (0.1065134194856116, 0.5639564367884091, 3.932712388889277),
           (11.60249308247187, -3.972853965665698, -15.9423941062914),
           (-41.70399613139459, 17.43639888205313, 44.35414519872813),
           (77.162935699427, -33.40235894210092, -81.80730925738993),
           (-71.31942824499214, 32.62606426397723, 73.20951985803202),
           (25.13112622477341, -12.24266895238567, -23.07032500287172))


# --------------------------------------------------------------------------- #
# display transform and metrics
# --------------------------------------------------------------------------- #
def exposure_from_reference(ref, key=MID_GREY, eps=1e-4):
    """[B, 3, H, W] linear reference -> [B, 1, 1, 1] exposure that maps its geometric-mean luminance to `key`."""
    luma = (ref * ref.new_tensor(LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return key / torch.exp(torch.log(luma.clamp(min=0.0) + eps).mean((1, 2, 3), keepdim=True))


def aces_filmic(x):
    a, b, c, d, e = ACES
    return ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)


def srgb_oetf(x):
    """Linear [0, 1] -> sRGB encoded (IEC 61966-2-1 piecewise curve)."""
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def display(linear, exposure):
    """Linear radiance [B, 3, H, W] -> display image in [0, 1]: exposure -> ACES filmic -> sRGB."""
    return srgb_oetf(aces_filmic(linear.clamp(min=0.0) * exposure))


def psnr(x, y):
    """Per-image PSNR in dB of [B, C, H, W] images in [0, 1] (peak 1; capped at 100 dB for identical images)."""
    mse = (x.float() - y.float()).square().mean((1, 2, 3))
    return -10.0 * torch.log10(mse.clamp(min=1e-10))


def ssim(x, y, window=11, sigma=1.5, k1=0.01, k2=0.03):
    """Per-image SSIM of [B, C, H, W] images in [0, 1]: Gaussian window, valid region only, channels averaged."""
    x, y = x.float(), y.float()
    c = x.shape[1]
    g = torch.arange(window, dtype=torch.float32, device=x.device) - (window - 1) / 2
    g = torch.exp(-g.square() / (2 * sigma ** 2))
    g = g / g.sum()
    gx, gy = g.view(1, 1, 1, -1).expand(c, 1, 1, -1), g.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    blur = lambda t: F.conv2d(F.conv2d(t, gx, groups=c), gy, groups=c)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = k1 ** 2, k2 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return s.mean((1, 2, 3))


def inferno(t):
    """t [...] in [0, 1] -> RGB [..., 3] in [0, 1]."""
    coef = torch.tensor(INFERNO, dtype=torch.float32, device=t.device)
    t = t.float().clamp(0.0, 1.0)[..., None]
    out = coef[6]
    for k in range(5, -1, -1):
        out = out * t + coef[k]
    return out.clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# comparison grid
# --------------------------------------------------------------------------- #
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 only has the fixed-size bitmap font
        return ImageFont.load_default()


def _uint8(img):
    """[3, H, W] float in [0, 1] -> uint8 [H, W, 3]."""
    return (img.clamp(0.0, 1.0) * 255.0 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


def comparison_grid(rows):
    """One row per entry of `rows`, columns [noisy | denoised | reference | abs error heat map], as a PIL image.

    Each entry: label, noisy / denoised / reference ([3, H, W] display images in [0, 1]) and psnr / ssim (noisy, denoised).
    The heat map shows the mean |denoised - reference| over channels on the display image, 0 .. ERR_MAX.
    """
    title_font, font = _font(24), _font(19)
    h, w = rows[0]["reference"].shape[-2:]
    header = 44
    canvas = Image.new("RGB", (4 * w, header + len(rows) * h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    text = lambda xy, s, f: draw.text(xy, s, fill=(255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    for c, title in enumerate(GRID_TITLES):
        draw.text((c * w + 14, 9), title, fill=(235, 235, 235), font=title_font)
    bar_w = min(200, w // 3)
    bar = _uint8(inferno(torch.linspace(0, 1, bar_w)).expand(14, bar_w, 3).permute(2, 0, 1))
    for r, row in enumerate(rows):
        y0 = header + r * h
        err = (row["denoised"] - row["reference"]).abs().mean(0)
        heat = inferno(err / ERR_MAX).permute(2, 0, 1)
        for c, img in enumerate((row["noisy"], row["denoised"], row["reference"], heat)):
            canvas.paste(Image.fromarray(_uint8(img)), (c * w, y0))
        text((10, y0 + 8), row["label"], font)
        for c in (0, 1):
            text((c * w + 10, y0 + h - 30), f"PSNR {row['psnr'][c]:.2f} dB   SSIM {row['ssim'][c]:.3f}", font)
        text((3 * w + 10, y0 + h - 30), f"mean |error| {float(err.mean()):.4f}", font)
        x_bar = 4 * w - bar_w - 14  # colour bar legend, top right of the heat map panel
        canvas.paste(Image.fromarray(bar), (x_bar, y0 + 10))
        text((x_bar, y0 + 28), "0", font)
        text((x_bar + bar_w - 42, y0 + 28), f"{ERR_MAX:g}", font)
    return canvas


# --------------------------------------------------------------------------- #
# recurrent unroll
# --------------------------------------------------------------------------- #
def model_input(noisy, hist, mask, normal, depth, albedo):
    """The 14 network channels of blueprint stage 5: 3 + 3 + 1 + 3 + 1 + 3."""
    return torch.cat([noisy, hist, mask, normal, depth, albedo], dim=1)


@torch.no_grad()
def frame_masks(batch):
    """Disocclusion mask of every frame t >= 1 (entry 0 is None). It depends on the G-buffers only, so it has no graph."""
    d, n, f = batch["depth"], batch["normal"], batch["flow"]
    return [None] + [disocclusion_mask(d[:, t], n[:, t], d[:, t - 1], n[:, t - 1], f[:, t]) for t in range(1, d.shape[1])]


def unroll(model, batch, criterion=None, tbptt=4, temporal=True, scaler=None, train=False, amp=True, keep=False, masks=None, eps=None,
           grad_scale=1.0):
    """Run the recurrent denoiser over all T frames of both noise streams -> (stats, preds).

    batch: tensors noisy_a / noisy_b [B, T, 3, H, W], albedo, normal, depth, flow [B, T, C, H, W]. The seedA and seedB
    sequences are stacked on the batch axis ([A; B], 2B samples); the network has no batch-dependent layers, so this
    equals two separate passes. temporal=False disables the history for every frame (history = the frame's own noisy
    input, mask 0 = the t = 0 input), i.e. the spatial-only denoiser; its temporal loss term is then 0.
    With train=True the loss is back-propagated once per TBPTT chunk of `tbptt` frames and the history is detached at
    each chunk start; gradients accumulate in .grad (scaled by `scaler` if given). The caller zeroes / steps.
    stats: mean-over-sequence losses as detached scalars (LOSS_KEYS; empty without a criterion);
    preds: per-frame [2B, 3, H, W] outputs, only with keep=True.
    eps: the demodulation epsilon (data.epsilon); only needed, together with batch["guard"], when the criterion has the
    relative-L2 term, which compares linear radiance (albedo re-modulated) instead of log-irradiance.
    grad_scale: multiplies the loss before back-propagation only (gradient accumulation passes 1 / micro-batches of the
    window, so the accumulated gradient is the mean over the window); the returned stats are never scaled.
    """
    if train and criterion is None:
        raise ValueError("train=True needs a criterion")
    noisy_a, noisy_b = batch["noisy_a"], batch["noisy_b"]
    albedo, normal, depth, flow = (batch[k] for k in ("albedo", "normal", "depth", "flow"))
    size, frames = depth.shape[:2]
    if temporal and masks is None:
        masks = frame_masks(batch)
    n_temporal = max(frames - 1, 1)
    stats = {k: depth.new_zeros(()) for k in LOSS_KEYS} if criterion is not None else {}
    preds, chunk_loss, hist = [], 0.0, None
    for t in range(frames):
        if t > 0 and t % tbptt == 0:
            hist = hist.detach()  # truncated BPTT: nothing flows back across a chunk boundary
        n_a, n_b = noisy_a[:, t], noisy_b[:, t]
        if t == 0 or not temporal:
            h_a, h_b, mask, prev = n_a, n_b, torch.zeros_like(depth[:, t]), None
        else:
            h_a, h_b = warp(hist, flow[:, t].repeat(2, 1, 1, 1)).chunk(2)
            mask = masks[t]
            prev = (h_a, h_b, mask)
        static = (normal[:, t], depth[:, t], albedo[:, t])
        x = torch.cat([model_input(n_a, h_a, mask, *static), model_input(n_b, h_b, mask, *static)])
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            hist = model(x)
        if keep:
            preds.append(hist.detach())
        if criterion is not None:
            p_a, p_b = hist.chunk(2)
            remod = None
            if criterion.uses_remod:
                if eps is None:
                    raise ValueError("the relative-L2 loss needs eps (data.epsilon) to re-modulate the albedo")
                remod = (albedo[:, t], batch["guard"][:, t], eps)
            parts = criterion(p_a, p_b, n_a, n_b, normal[:, t], depth[:, t], temporal=prev, remod=remod)
            w = criterion.weights
            loss = (w["radiance_l1"] * parts["radiance_l1"] + w["edge_gradient"] * parts["edge_gradient"]) / frames \
                + w["temporal"] * parts["temporal"] / n_temporal
            for key in OPTIONAL_WEIGHTS:  # radiance_rel_l2 / edge_smooth: in `parts` only when the criterion has them on
                if key in parts:
                    loss = loss + w[key] * parts[key] / frames
                    stats[key] += parts[key].detach() / frames
            chunk_loss = chunk_loss + loss
            stats["total"] += loss.detach()
            stats["radiance_l1"] += parts["radiance_l1"].detach() / frames
            stats["edge_gradient"] += parts["edge_gradient"].detach() / frames
            stats["temporal"] += parts["temporal"].detach() / n_temporal
        if train and ((t + 1) % tbptt == 0 or t == frames - 1):
            chunk_loss = chunk_loss * grad_scale
            (scaler.scale(chunk_loss) if scaler is not None else chunk_loss).backward()
            chunk_loss = 0.0
    return stats, preds


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}


def _ref_mean(x, has_ref):
    """Mean over the frames that have a 512-SPP reference (NaN if there are none). A NaN / Inf metric of a scored frame is
    NOT skipped: a diverging model must show up as NaN, not as the mean of its surviving frames."""
    x = x[has_ref]
    return float(x.mean()) if x.numel() else float("nan")


@torch.no_grad()
def validate(model, criterion, loader, device, eps, tbptt, amp, grid_scenes=(), grid_frames=()):
    """Score noisy / spatial-only / full against the 512-SPP references -> (metrics, grid rows).

    metrics = {"loss": {...}, "variants": {name: {"psnr", "ssim", "bias", "flicker", "psnr_frame", "ssim_frame"}}}.
    flicker = mean |mask * (O_t - warp(O_t-1))| of the log-demodulated output over frames 1.. (lower = more stable).
    """
    model.eval()
    dataset = loader.dataset
    n_seq, frames = len(dataset), dataset.seq_len
    shape = (len(VARIANTS), n_seq, 2, frames)
    psnr_, ssim_, bias_ = (torch.full(shape, float("nan"), dtype=torch.float64) for _ in range(3))
    has_ref = torch.zeros(shape[1:], dtype=torch.bool)  # [sequence, seed, frame]: frames that are scored
    flicker = torch.zeros(len(VARIANTS), dtype=torch.float64)
    losses = dict.fromkeys(LOSS_KEYS, 0.0)
    rows, seen = [], 0
    for batch in loader:
        batch = to_device(batch, device)
        size = batch["depth"].shape[0]
        masks = frame_masks(batch)
        stats, full = unroll(model, batch, criterion, tbptt, True, amp=amp, keep=True, masks=masks, eps=eps)
        _, spatial = unroll(model, batch, None, tbptt, False, amp=amp, keep=True)
        noisy = [torch.cat([batch["noisy_a"][:, t], batch["noisy_b"][:, t]]) for t in range(frames)]
        for k in LOSS_KEYS:
            losses[k] += float(stats[k]) * size
        for t in range(frames):
            alb, guard = batch["albedo"][:, t], batch["guard"][:, t]
            ref = batch["refs"][:, t]
            exposure = exposure_from_reference(ref)
            ref_d = display(ref, exposure)
            valid = batch["ref_valid"][:, t].cpu()
            has_ref[seen:seen + size, :, t] = valid[:, None]
            shown = {}
            for v, seq in enumerate((noisy, spatial, full)):
                for s, pred in enumerate(seq[t].chunk(2)):
                    d = display(remodulate(pred, alb, guard, eps), exposure)
                    p, q, b = psnr(d, ref_d).double().cpu(), ssim(d, ref_d).double().cpu(), (d - ref_d).mean((1, 2, 3)).double().cpu()
                    for table, val in ((psnr_, p), (ssim_, q), (bias_, b)):
                        table[v, seen:seen + size, s, t] = torch.where(valid, val, torch.full_like(val, float("nan")))
                    shown[v, s] = (d, p, q)
            for i in range(size):
                if valid[i] and seen + i in grid_scenes and t in grid_frames:
                    rows.append({"key": (seen + i, t), "label": f"val/{dataset.dirs[seen + i].name}  frame {t}",
                                 "noisy": shown[0, 0][0][i].cpu(), "denoised": shown[2, 0][0][i].cpu(), "reference": ref_d[i].cpu(),
                                 "psnr": (float(shown[0, 0][1][i]), float(shown[2, 0][1][i])),
                                 "ssim": (float(shown[0, 0][2][i]), float(shown[2, 0][2][i]))})
            if t > 0:
                m2, f2 = masks[t].repeat(2, 1, 1, 1), batch["flow"][:, t].repeat(2, 1, 1, 1)
                for v, seq in enumerate((noisy, spatial, full)):
                    flicker[v] += float((m2 * (seq[t] - warp(seq[t - 1], f2)).abs()).mean()) * size / (frames - 1)
        seen += size
    metrics = {"loss": {k: v / n_seq for k, v in losses.items()},
               "variants": {name: {"psnr": _ref_mean(psnr_[v], has_ref), "ssim": _ref_mean(ssim_[v], has_ref),
                                   "bias": _ref_mean(bias_[v], has_ref), "flicker": float(flicker[v]) / n_seq,
                                   "psnr_frame": [_ref_mean(psnr_[v, :, :, t], has_ref[:, :, t]) for t in range(frames)],
                                   "ssim_frame": [_ref_mean(ssim_[v, :, :, t], has_ref[:, :, t]) for t in range(frames)]}
                            for v, name in enumerate(VARIANTS)}}
    return metrics, sorted(rows, key=lambda r: r["key"])


def describe_validation(metrics):
    """ASCII summary table of one validation pass."""
    var = metrics["variants"]
    last = len(var["full"]["psnr_frame"]) - 1
    lines = ["  validation vs 512-SPP reference (ACES + sRGB display, both seeds)   PSNR dB / SSIM",
             f"    {'':14s}{'all frames':>18s}{'frame 0':>18s}{'frame ' + str(last):>18s}"]
    for name, label in (("noisy", "1-SPP noisy"), ("spatial", "spatial-only"), ("full", "full")):
        v = var[name]
        cells = [(v["psnr"], v["ssim"]), (v["psnr_frame"][0], v["ssim_frame"][0]), (v["psnr_frame"][last], v["ssim_frame"][last])]
        lines.append(f"    {label:14s}" + "".join(f"{p:>11.2f} /{q:6.3f}" for p, q in cells))
    lines.append("    bias (signed mean display error) " + "  ".join(f"{n} {var[n]['bias']:+.4f}" for n in VARIANTS)
                 + "   | flicker " + "  ".join(f"{n} {var[n]['flicker']:.4f}" for n in VARIANTS))
    for name, label in (("spatial", "spatial-only"), ("full", "full")):
        lines.append(f"    PSNR by frame, {label}: " + " ".join(f"{p:.2f}" for p in var[name]["psnr_frame"]))
    return "\n".join(lines)


def log_validation(writer, metrics, epoch):
    for k, v in metrics["loss"].items():
        writer.add_scalar(f"val/loss_{k}", v, epoch)
    last = len(metrics["variants"]["full"]["psnr_frame"]) - 1
    for name, v in metrics["variants"].items():
        for key in ("psnr", "ssim", "bias", "flicker"):
            writer.add_scalar(f"val/{key}_{name}", v[key], epoch)
        for tag, t in (("f0", 0), (f"f{last}", last)):
            writer.add_scalar(f"val_{tag}/psnr_{name}", v["psnr_frame"][t], epoch)
            writer.add_scalar(f"val_{tag}/ssim_{name}", v["ssim_frame"][t], epoch)


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
RECIPE_ARGS = ("tag", "batch_size", "accum_steps", "tbptt", "grad_clip", "lr", "weight_decay")  # must match on --resume


def save_checkpoint(path, state, retries=5):
    """Atomic and durable: written to <name>.tmp, flushed to disk, then renamed over `path`, so a crash or power loss during
    the write can never leave a truncated checkpoint behind. The rename is retried briefly: on Windows a virus scanner or
    indexer can hold the target open for a moment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def recipe_mismatches(state, args, criterion):
    """How the run stored in a last*.pt differs from this invocation: its tag (= output files) and its training recipe.
    Older checkpoints lack some fields; those are not compared (accum_steps None = before accumulation existed = 1)."""
    stored, out = state.get("args", {}), []
    for key in RECIPE_ARGS:
        if key not in stored:
            continue
        old, new = stored[key], getattr(args, key)
        if key == "accum_steps":
            old = old or 1
        if old != new:
            out.append(f"{key} {old!r} (now {new!r})")
    if "loss_weights" in state and state["loss_weights"] != criterion.weights:
        out.append(f"loss weights {state['loss_weights']} (now {criterion.weights})")
    now_cfg = {"target_clamp": criterion.target_clamp, "rel_l2_eps": criterion.rel_l2_eps, "smooth_sigma": criterion.smooth_sigma}
    if "loss_cfg" in state and state["loss_cfg"] != now_cfg:
        out.append(f"loss settings {state['loss_cfg']} (now {now_cfg})")
    return out


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, state=None):
    """Restore model (+ optimizer / scheduler / scaler / RNG when given); returns the checkpoint dict (`state` = already loaded)."""
    state = torch.load(path, map_location="cpu", weights_only=True) if state is None else state
    model.load_state_dict(state["model"])
    for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
        if obj is not None:
            obj.load_state_dict(state[key])
    if optimizer is not None and "rng" in state:
        torch.set_rng_state(state["rng"]["cpu"])
        if torch.cuda.is_available() and len(state["rng"]["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def window_sizes(steps, accum):
    """Micro-batches per optimizer step over one epoch: full windows of `accum`, then a shorter trailing one (45, 4 -> 11 x 4 + 1)."""
    return [min(accum, steps - s) for s in range(0, steps, accum)]


def optimizer_step(model, optimizer, scaler, grad_clip):
    """unscale -> global gradient-norm clip -> step -> update. Returns the norm before clipping (non-finite = fp16 step skipped)."""
    scaler.unscale_(optimizer)
    gnorm = clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else float("inf"))
    scaler.step(optimizer)
    scaler.update()
    return float(gnorm)


def train_epoch(model, criterion, optimizer, scaler, loader, device, args, amp, writer, step0, epoch):
    """One pass over the training loader -> epoch statistics dict."""
    model.train()
    steps = len(loader)
    it = iter(loader)
    wait = peak_first = reserved_first = 0.0
    per_step, gnorms = defaultdict(list), []
    bar = None
    if sys.stderr.isatty():
        from tqdm import tqdm
        bar = tqdm(total=steps, desc=f"epoch {epoch + 1}/{args.epochs}", ncols=110, leave=False)
    t_start = time.perf_counter()
    windows = window_sizes(steps, args.accum_steps)
    i, gnorm = 0, float("nan")
    for win in windows:  # one optimizer step per window of `win` micro-batches
        optimizer.zero_grad(set_to_none=True)
        for _ in range(win):
            t0 = time.perf_counter()
            batch = next(it)
            wait += time.perf_counter() - t0
            batch = to_device(batch, device)
            stats, _ = unroll(model, batch, criterion, args.tbptt, True, scaler=scaler, train=True, amp=amp, eps=args.eps,
                              grad_scale=1.0 / win)
            row = {k: float(v) for k, v in stats.items()}  # host sync: this micro-batch is finished before the next fetch
            for k, v in row.items():
                per_step[k].append(v)
                writer.add_scalar(f"train/{k}" if k != "total" else "train/loss", v, step0 + i)
            if device.type == "cuda" and i == 0:
                peak_first, reserved_first = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                torch.cuda.reset_peak_memory_stats()  # the remaining steps give the steady-state peak (no cuDNN autotune)
            i += 1
            if bar is not None:
                bar.update(1)
        gnorm = optimizer_step(model, optimizer, scaler, args.grad_clip)
        if math.isfinite(gnorm):
            gnorms.append(gnorm)
            writer.add_scalar("train/grad_norm", gnorm, step0 + i - 1)  # x axis = micro-batches, like the losses
        writer.add_scalar("train/loss_scale", scaler.get_scale() if scaler.is_enabled() else 1.0, step0 + i - 1)
        shown = f"{gnorm:.2f}" if math.isfinite(gnorm) else "-"  # "-": the fp16 step was skipped (overflow)
        if bar is not None:
            bar.set_postfix(loss=f"{row['total']:.4f}", gnorm=shown)
        elif i // 5 > (i - win) // 5 or i == steps:  # a multiple of 5 micro-batches was reached inside this window
            print(f"    step {i:3d}/{steps}  loss {row['total']:.4f}  gnorm {shown}", flush=True)
    if bar is not None:
        bar.close()
    elapsed = time.perf_counter() - t_start
    peak_steady = reserved = free = total = 0.0
    if device.type == "cuda":
        peak_steady, reserved = torch.cuda.max_memory_allocated(), max(reserved_first, torch.cuda.max_memory_reserved())
        free, total = torch.cuda.mem_get_info()  # device-wide, so it includes the CUDA context and any other process
    gn = np.array(gnorms) if gnorms else np.zeros(1)
    return {"seconds": elapsed, "data_wait": wait, "steps": steps, "step_losses": per_step["total"],
            "loss": {k: float(np.mean(v)) for k, v in per_step.items()}, "peak_gb": max(peak_first, peak_steady) / 1e9,
            "peak_steady_gb": peak_steady / 1e9, "reserved_gb": reserved / 1e9, "device_used_gb": (total - free) / 1e9,
            "device_total_gb": total / 1e9, "skipped": len(windows) - len(gnorms), "opt_steps": len(windows),
            "grad_norm_median": float(np.median(gn)), "clipped": float((gn > args.grad_clip).mean()) if args.grad_clip > 0 else 0.0}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="LuminaRT recurrent Noise2Noise training (defaults from configs/default.yaml).")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, help="length of the cosine schedule (config: training.epochs)")
    ap.add_argument("--batch-size", type=int, help="sequences per step (config: training.batch_size)")
    ap.add_argument("--lr", type=float, help="peak learning rate (config: training.learning_rate)")
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--tbptt", type=int, help="truncated-BPTT chunk length in frames (config: training.tbptt_steps)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="global gradient-norm clip, 0 disables")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (persistent, pinned memory; config: training.workers, default 4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", nargs="?", const="last", default=None, metavar="CKPT",
                    help="continue from CKPT (default: <ckpt-dir>/last.pt)")
    ap.add_argument("--overwrite", action="store_true", help="start over although <ckpt-dir>/last.pt exists")
    ap.add_argument("--stop-after", type=int, default=None, metavar="N", help="stop after N epochs of this invocation")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--log-dir", default=None,
                    help="TensorBoard events and val_grids/ go here (default runs/luminart, or runs/luminart_<tag>)")
    ap.add_argument("--finetune-from", default=None, metavar="CKPT",
                    help="start from the model weights of CKPT (optimizer / scheduler / scaler start fresh); needs --tag")
    ap.add_argument("--tag", default=None,
                    help="name of this run: writes best_<tag>.pt / last_<tag>.pt and runs/luminart_<tag>/, and applies the "
                         "config's finetune.<tag> profile (epochs, lr, loss weights ...) when it has one")
    ap.add_argument("--profile", default=None, metavar="NAME",
                    help="apply the config's finetune.<NAME> profile although the run has another --tag (default: the tag itself)")
    ap.add_argument("--accum-steps", type=int, default=None,
                    help="micro-batches per optimizer step = gradient accumulation (config: training.accum_steps, default 1)")
    ap.add_argument("--target-clamp", type=float, default=None,
                    help="linear-radiance clamp on the relative-L2 target (config: training.target_clamp / finetune.<tag>)")
    ap.add_argument("--rel-l2-eps", type=float, default=None,
                    help="floor of the relative-L2 denominator, stopgrad(C)^2 + eps (config: training.rel_l2_eps / finetune.<tag>)")
    ap.add_argument("--loss-weight", action="append", default=[], metavar="TERM=W",
                    help="override one loss weight, e.g. --loss-weight edge_smooth=0.1 (repeatable)")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: only the first N training sequences")
    ap.add_argument("--limit-val", type=int, default=None, help="debug: only the first N validation sequences")
    args = ap.parse_args(argv)
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        ap.error("--tag may only contain letters, digits, '_', '.' and '-'")
    if args.finetune_from and args.resume is not None:
        ap.error("--finetune-from starts a new run and --resume continues one: use only one of them")
    cfg = yaml.safe_load(resolve(args.config).read_text())
    tc = dict(cfg["training"])
    profiles = cfg.get("finetune") or {}
    if args.profile is not None and args.profile not in profiles:
        ap.error(f"unknown --profile {args.profile!r}: the config has {sorted(profiles)}")
    pname = args.profile or args.tag
    profile = dict(profiles[pname]) if pname in profiles else {}
    init_from = profile.pop("init_from", None)  # a profile may name the checkpoint it starts from
    if args.finetune_from is None and args.resume is None:
        if init_from and not args.tag:
            ap.error(f"profile {pname!r} fine-tunes {init_from}: give the run a --tag, so that the source run's best.pt / "
                     "last.pt can never be overwritten")
        args.finetune_from = init_from
    if args.finetune_from and not args.tag:
        ap.error("--finetune-from needs --tag, so that the source run's best.pt / last.pt can never be overwritten")
    tc.update(profile)  # finetune.<name> overrides training: epochs, learning_rate, accum_steps, loss_weights, target_clamp ...
    missing = [k for k in DEFAULT_WEIGHTS if k not in tc["loss_weights"]]
    if missing:
        where = f"finetune.{pname}.loss_weights (it replaces training.loss_weights)" if "loss_weights" in profile else "training.loss_weights"
        ap.error(f"{where} must list every base loss term: missing {missing} (give 0 to switch one off)")
    if args.target_clamp is not None:
        tc["target_clamp"] = args.target_clamp
    if args.rel_l2_eps is not None:
        tc["rel_l2_eps"] = args.rel_l2_eps
    for item in args.loss_weight:
        term, _, value = item.partition("=")
        if term not in (*DEFAULT_WEIGHTS, *OPTIONAL_WEIGHTS) or not value:
            ap.error(f"--loss-weight expects TERM=WEIGHT with TERM in {[*DEFAULT_WEIGHTS, *OPTIONAL_WEIGHTS]}, got {item!r}")
        try:
            weight = float(value)
        except ValueError:
            ap.error(f"--loss-weight {item!r}: {value!r} is not a number")
        if not (math.isfinite(weight) and weight >= 0):
            ap.error(f"--loss-weight {item!r}: a weight must be finite and >= 0")
        tc["loss_weights"] = {**tc["loss_weights"], term: weight}
    cfg["training"] = tc
    args.profile = pname if pname in profiles else None
    for name, key in (("epochs", "epochs"), ("batch_size", "batch_size"), ("lr", "learning_rate"),
                      ("weight_decay", "weight_decay"), ("tbptt", "tbptt_steps")):
        if getattr(args, name) is None:
            setattr(args, name, tc[key])
    if args.accum_steps is None:
        args.accum_steps = tc.get("accum_steps", 1)
    if args.workers is None:
        args.workers = tc.get("workers", 4)
    for name in ("epochs", "batch_size", "tbptt", "accum_steps"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.workers < 0:
        ap.error("--workers must be >= 0")
    args.eps = cfg["data"]["epsilon"]  # demodulation epsilon: the relative-L2 loss re-modulates the albedo with it
    return args, cfg


def main():
    args, cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    tag = f"_{args.tag}" if args.tag else ""
    ckpt_dir, log_dir = resolve(args.ckpt_dir), resolve(args.log_dir or f"runs/luminart{tag}")
    last_path, best_path = ckpt_dir / f"last{tag}.pt", ckpt_dir / f"best{tag}.pt"
    resume = None if args.resume is None else (last_path if args.resume == "last" else resolve(args.resume))
    finetune = resolve(args.finetune_from) if args.finetune_from else None
    if resume is None and not args.overwrite:
        existing = [p for p in (last_path, best_path) if p.exists()]
        if existing:
            sys.exit(f"{' and '.join(str(p) for p in existing)} exist(s): pass --resume to continue that run or --overwrite to start over")
    if resume is not None and not resume.exists():
        sys.exit(f"cannot resume: {resume} does not exist")
    if finetune is not None and not finetune.exists():
        sys.exit(f"cannot fine-tune: {finetune} does not exist")
    if finetune is not None and finetune.resolve() in (last_path.resolve(), best_path.resolve()):
        sys.exit(f"{finetune} is one of this run's own output files: choose another --tag")

    model = LuminaRTNet.from_config(cfg["model"]).to(device)
    criterion = LuminaLoss.from_config(cfg["training"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best_psnr = 0, -math.inf
    if finetune is not None:
        src = load_checkpoint(finetune, model)  # model weights only: optimizer, scheduler and scaler start fresh
        sv = src["val"]["variants"]["full"]
        print(f"fine-tuning from {finetune} (epoch {src['epoch']}: val full PSNR {sv['psnr']:.2f} dB, SSIM {sv['ssim']:.3f}, "
              f"bias {sv['bias']:+.4f}); writing {best_path.name} / {last_path.name} / {log_dir}", flush=True)
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if "optimizer" not in state:
            sys.exit(f"{resume} has no optimizer state (a best*.pt snapshot): resume from the run's last*.pt, or start a new "
                     f"run from its weights with --finetune-from {resume} --tag NAME")
        stored_tag = state.get("args", {}).get("tag")
        mismatches = recipe_mismatches(state, args, criterion)
        if mismatches:
            owner = f"the run --tag {stored_tag}" if stored_tag else "the untagged base run"
            sys.exit(f"{resume} belongs to {owner}, trained with other settings than this command: {'; '.join(mismatches)}. "
                     f"Resume it with that run's own command line plus --resume, so that it keeps its recipe and its own files")
        load_checkpoint(resume, model, optimizer, scheduler, scaler, state=state)
        if scheduler.T_max != args.epochs:  # the cosine length is restored from the checkpoint; a mismatch would silently bend the lr curve
            sys.exit(f"{resume} belongs to a {scheduler.T_max}-epoch cosine schedule but this run has --epochs {args.epochs}: "
                     f"continue it with --epochs {scheduler.T_max}, or drop --resume and pass --overwrite to start over")
        start_epoch, best_psnr = state["epoch"], state["best_psnr"]
        if best_path.exists():  # best*.pt is written before last*.pt: after a crash between the two it holds the newer record
            best_psnr = max(best_psnr, torch.load(best_path, map_location="cpu", weights_only=True).get("best_psnr", -math.inf))
        print(f"resumed {resume} after {start_epoch} completed epoch(s), best val PSNR {best_psnr:.2f} dB")

    train_ds = LuminaDataset("train", cfg=cfg["data"])
    val_ds = LuminaDataset("val", cfg=cfg["data"])
    if args.limit_train:
        train_ds.dirs = train_ds.dirs[:args.limit_train]
    if args.limit_val:
        val_ds.dirs = val_ds.dirs[:args.limit_val]
    pin, workers = device.type == "cuda", args.workers
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=workers,
                              persistent_workers=workers > 0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=workers, persistent_workers=workers > 0,
                            pin_memory=pin, prefetch_factor=1 if workers else None)
    if len(train_loader) == 0:
        sys.exit(f"batch size {args.batch_size} is larger than the {len(train_ds)} training sequences")
    grid_scenes = set(np.linspace(0, len(val_ds) - 1, 3).round().astype(int).tolist())
    grid_frames = (0, val_ds.seq_len - 1)

    from torch.utils.tensorboard import SummaryWriter  # not at import time: DataLoader workers re-import this module
    writer = SummaryWriter(log_dir=str(log_dir), purge_step=start_epoch * len(train_loader))
    print(f"LuminaRT {count_parameters(model):,} parameters | {device} | amp {amp} | batch {args.batch_size} x 8 frames x 2 seeds"
          + (f" x {args.accum_steps} accumulated (effective batch {args.batch_size * args.accum_steps})" if args.accum_steps > 1 else "")
          + f", tbptt {args.tbptt}, grad clip {args.grad_clip:g} | {len(train_ds)} train / {len(val_ds)} val sequences, "
          f"{len(train_loader)} steps/epoch, {workers} workers | lr {args.lr:g} cosine over {args.epochs} epochs", flush=True)
    print("loss weights: " + ", ".join(f"{k} {v:g}" for k, v in criterion.weights.items())
          + (f" | relative-L2 target clamp {criterion.target_clamp:g}, eps {criterion.rel_l2_eps:g}" if criterion.uses_remod else "")
          + (f" | smoothness range sigma {criterion.smooth_sigma:g}" if criterion.uses_smooth else ""),
          flush=True)

    ran = 0
    try:
        for epoch in range(start_epoch, args.epochs):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t_epoch = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            tr = train_epoch(model, criterion, optimizer, scaler, train_loader, device, args, amp, writer,
                             epoch * len(train_loader), epoch)
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t_val = time.perf_counter()
            metrics, rows = validate(model, criterion, val_loader, device, cfg["data"]["epsilon"], args.tbptt, amp,
                                     grid_scenes, grid_frames)
            val_seconds = time.perf_counter() - t_val
            val_peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

            grid_path = log_dir / "val_grids" / f"epoch_{epoch + 1:03d}.png"
            if rows:
                grid_path.parent.mkdir(parents=True, exist_ok=True)
                grid = comparison_grid(rows)
                grid.save(grid_path, compress_level=6)
                writer.add_image("val/grid", np.asarray(grid.resize((grid.width // 2, grid.height // 2), Image.LANCZOS)),
                                 epoch + 1, dataformats="HWC")
            full_psnr = metrics["variants"]["full"]["psnr"]
            improved = math.isfinite(full_psnr) and full_psnr > best_psnr  # a NaN epoch (diverged) never becomes best
            best_psnr = full_psnr if improved else best_psnr
            summary = {"epoch": epoch + 1, "best_psnr": best_psnr, "val": metrics, "model_cfg": cfg["model"], "args": vars(args),
                       "loss_weights": criterion.weights,
                       "loss_cfg": {"target_clamp": criterion.target_clamp, "rel_l2_eps": criterion.rel_l2_eps,
                                    "smooth_sigma": criterion.smooth_sigma}}
            if improved:
                save_checkpoint(best_path, {**summary, "model": model.state_dict()})
            save_checkpoint(last_path, {**summary, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                        "rng": {"cpu": torch.get_rng_state(),
                                                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}})

            for k, v in tr["loss"].items():
                writer.add_scalar(f"epoch/train_{k}", v, epoch + 1)
            log_validation(writer, metrics, epoch + 1)
            writer.add_scalar("train/lr", lr, epoch + 1)
            writer.add_scalar("train/grad_clipped_fraction", tr["clipped"], epoch + 1)
            writer.add_scalar("time/epoch_seconds", time.perf_counter() - t_epoch, epoch + 1)
            writer.add_scalar("time/data_wait_seconds", tr["data_wait"], epoch + 1)
            writer.add_scalar("mem/train_peak_gb", tr["peak_gb"], epoch + 1)
            writer.add_scalar("mem/train_reserved_gb", tr["reserved_gb"], epoch + 1)
            writer.add_scalar("mem/val_peak_gb", val_peak, epoch + 1)
            writer.flush()

            fifths = [float(np.mean(c)) for c in np.array_split(np.array(tr["step_losses"]), 5)]
            tl = tr["loss"]
            print(f"epoch {epoch + 1}/{args.epochs}  {time.perf_counter() - t_epoch:.1f} s "
                  f"(train {tr['seconds']:.1f} s, data wait {tr['data_wait']:.1f} s = {100 * tr['data_wait'] / tr['seconds']:.1f}%, "
                  f"val {val_seconds:.1f} s)  lr {lr:.2e}\n"
                  f"  train loss {tl['total']:.4f} (radiance {tl['radiance_l1']:.4f}, "
                  f"{'rel-L2 ' + format(tl['radiance_rel_l2'], '.4f') + ', ' if criterion.uses_remod else ''}"
                  f"edge {tl['edge_gradient']:.4f}, "
                  f"{'smooth ' + format(tl['edge_smooth'], '.4f') + ', ' if criterion.uses_smooth else ''}"
                  f"temporal {tl['temporal']:.4f}); by fifth of the epoch: " + " ".join(f"{f:.4f}" for f in fifths) + "\n"
                  f"  grad norm median {tr['grad_norm_median']:.3f}, clipped {100 * tr['clipped']:.0f}% of {tr['opt_steps']} optimizer steps"
                  f"{' (' + str(args.accum_steps) + ' micro-batches each)' if args.accum_steps > 1 else ''}, "
                  f"{tr['skipped']} skipped (fp16 overflow)\n"
                  f"  peak VRAM: allocated {tr['peak_gb']:.2f} GB (steady state {tr['peak_steady_gb']:.2f} GB, validation "
                  f"{val_peak:.2f} GB), reserved by PyTorch {tr['reserved_gb']:.2f} GB, in use on the whole device "
                  f"(all processes) {tr['device_used_gb']:.2f} of {tr['device_total_gb']:.2f} GB\n"
                  f"{describe_validation(metrics)}\n"
                  f"  val loss {metrics['loss']['total']:.4f} | {'NEW BEST ' if improved else ''}full PSNR {full_psnr:.2f} dB"
                  + (f" | grid {grid_path}" if rows else ""), flush=True)
            ran += 1
            if args.stop_after and ran >= args.stop_after and epoch + 1 < args.epochs:
                print(f"stopped after {ran} epoch(s) as requested; `train.py --resume` continues with epoch {epoch + 2}")
                break
    except KeyboardInterrupt:
        print(f"\ninterrupted: {last_path} holds the last completed epoch; `train.py --resume` continues from there")
    finally:
        writer.close()
        del train_loader, val_loader


if __name__ == "__main__":
    main()
