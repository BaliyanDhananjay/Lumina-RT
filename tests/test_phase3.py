"""Phase 3 checkpoint tests: display transform + metrics, recurrent unroll / TBPTT, validation, checkpoints, CLI.

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_phase3.py
Needs the rendered dataset (validation references for every frame, data_gen/add_val_references.py) and a CUDA GPU for the
fp16 and command-line tests; the tests that read dataset/ are skipped (with the reason) in a code-only clone that does not have it.
"""
import contextlib
import functools
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data_gen"))
import train as T  # noqa: E402
from dataset import LuminaDataset, remodulate, transform  # noqa: E402
from losses import LuminaLoss, edge_aware_smoothness_loss, relative_l2, symmetric_n2n_l1, symmetric_relative_l2  # noqa: E402
from model import LuminaRTNet  # noqa: E402
from warping import warp  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
DATASET_DIR = ROOT / CFG["data"]["dataset_dir"]  # an absolute dataset_dir in the config is kept as it is
HAVE_DATASET = all(any((DATASET_DIR / split).glob("seq_*")) for split in ("train", "val"))
NEED_DATASET = "needs the rendered dataset/ (train/ and val/ sequences, see data_gen/generate_dataset.py)"
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"


@functools.lru_cache(maxsize=None)
def val_seq(i):
    return LuminaDataset("val").load(i)


def crop_batch(i=0, size=64, corners=((120, 150), (300, 40)), device="cpu"):
    """Batch of two real validation crops of scene i in the layout `unroll` expects."""
    s = val_seq(i)
    crops = [transform(s, top=top, left=left, size=size) for top, left in corners]
    return {k: torch.stack([c[k] for c in crops]).to(device) for k in ("noisy_a", "noisy_b", "albedo", "guard", "normal", "depth", "flow")}


def aces_ref(x):
    return min(max((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0), 1.0)


def srgb_ref(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def ssim_ref(x, y):
    """Independent SSIM: scipy Gaussian filter (sigma 1.5, 11 taps), 5-pixel border cropped, channels averaged."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    f = lambda im: gaussian_filter(im, sigma=1.5, truncate=3.5, mode="reflect")[5:-5, 5:-5]
    out = []
    for ch in range(x.shape[0]):
        a, b = x[ch].astype(np.float64), y[ch].astype(np.float64)
        mx, my = f(a), f(b)
        vx, vy, cxy = f(a * a) - mx * mx, f(b * b) - my * my, f(a * b) - mx * my
        out.append((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())
    return float(np.mean(out))


# --------------------------------------------------------------------------- #
class TestDisplayTransformAndMetrics(unittest.TestCase):
    def test_aces_and_srgb_match_scalar_reference_implementations(self):
        xs = [0.0, 1e-4, 0.0031308, 0.01, 0.18, 0.5, 1.0, 3.0, 50.0, 1e6]
        torch.testing.assert_close(T.aces_filmic(torch.tensor(xs)), torch.tensor([aces_ref(x) for x in xs]), rtol=1e-5, atol=1e-6)
        us = [0.0, 0.001, 0.0031308, 0.0031309, 0.18, 0.5, 0.9, 1.0]
        torch.testing.assert_close(T.srgb_oetf(torch.tensor(us)), torch.tensor([srgb_ref(u) for u in us]), rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(float(T.aces_filmic(torch.tensor(0.18))), 0.2669, places=3)  # mid grey
        self.assertAlmostEqual(float(T.srgb_oetf(torch.tensor(0.18))), 0.4614, places=3)
        self.assertEqual(float(T.aces_filmic(torch.tensor(1e6))), 1.0)
        a = T.aces_filmic(torch.linspace(0, 20, 500))
        self.assertTrue(bool((a[1:] >= a[:-1]).all()))

    def test_exposure_maps_geometric_mean_to_mid_grey_and_ignores_the_variant(self):
        ref = torch.rand(2, 3, 40, 40) + 0.05
        e = T.exposure_from_reference(ref)
        luma = (ref * torch.tensor(T.LUMA).view(1, 3, 1, 1)).sum(1)
        geo = torch.exp(torch.log(luma + 1e-4).mean((1, 2)))
        torch.testing.assert_close(e.flatten() * geo, torch.full((2,), T.MID_GREY))
        shown = T.display(ref, e)
        scaled = T.display(ref * 7.0, T.exposure_from_reference(ref * 7.0))   # a brighter scene is exposed the same way
        self.assertLess(float((shown - scaled).abs().max()), 1e-3)
        # no per-variant correction: an image that is 20% too dark stays visibly darker than the reference
        self.assertLess(float(T.display(ref * 0.8, e).mean()), float(shown.mean()) - 0.01)

    def test_psnr_matches_the_definition(self):
        x, y = torch.rand(3, 3, 24, 24), torch.rand(3, 3, 24, 24)
        want = [10 * np.log10(1.0 / float((x[i].double() - y[i].double()).square().mean())) for i in range(3)]
        torch.testing.assert_close(T.psnr(x, y).double(), torch.tensor(want), rtol=1e-5, atol=1e-4)
        self.assertEqual(float(T.psnr(x, x)[0]), 100.0)

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_ssim_matches_an_independent_scipy_implementation_on_real_frames(self):
        s = val_seq(0)
        eps = CFG["data"]["epsilon"]
        ref = s["ref"][None]
        exposure = T.exposure_from_reference(ref)
        noisy = remodulate(s["noisy_a"][0], s["albedo"][0], s["guard"][0], eps)[None]
        x, y = T.display(noisy, exposure), T.display(ref, exposure)
        x_blur = (x + 0.03 * torch.randn_like(x)).clamp(0, 1)
        for a, b in ((x, y), (x_blur, y), (y, y), (torch.rand(1, 3, 80, 96), torch.rand(1, 3, 80, 96))):
            self.assertAlmostEqual(float(T.ssim(a, b)[0]), ssim_ref(a[0].numpy(), b[0].numpy()), places=5)
        self.assertAlmostEqual(float(T.ssim(y, y)[0]), 1.0, places=6)
        self.assertLess(float(T.ssim(x, y)[0]), 0.9)           # 1-SPP noise is far from the reference

    def test_inferno_matches_matplotlib_anchor_colours(self):
        t = torch.tensor([0.0, 0.25, 0.5, 1.0])
        want = torch.tensor([[0.0015, 0.0005, 0.0139], [0.3416, 0.0627, 0.4306], [0.7330, 0.2157, 0.3294], [0.9882, 0.9985, 0.6446]])
        self.assertLess(float((T.inferno(t) - want).abs().max()), 0.04)
        luma = (T.inferno(torch.linspace(0.02, 0.98, 25)) * torch.tensor(T.LUMA)).sum(-1)
        self.assertTrue(bool((luma[1:] > luma[:-1]).all()), "inferno must get brighter with the error")

    def test_comparison_grid_layout(self):
        h = w = 256
        rows = [{"label": f"row {i}", "noisy": torch.rand(3, h, w), "denoised": torch.rand(3, h, w), "reference": torch.rand(3, h, w),
                 "psnr": (10.0, 20.0), "ssim": (0.1, 0.9)} for i in range(2)]
        img = T.comparison_grid(rows)
        self.assertEqual(img.size, (4 * w, 44 + 2 * h))
        px = np.asarray(img)
        for r in range(2):                    # the reference panel carries no overlay: it must be the input image
            panel = px[44 + r * h:44 + (r + 1) * h, 2 * w:3 * w]
            self.assertTrue(np.array_equal(panel, T._uint8(rows[r]["reference"])))
        err = (rows[1]["denoised"] - rows[1]["reference"]).abs().mean(0)   # the heat panel is inferno(|error| / 0.25)
        heat = T._uint8(T.inferno(err / T.ERR_MAX).permute(2, 0, 1))
        y0 = 44 + h                                                         # second row, clear of the legend and captions
        self.assertTrue(np.array_equal(px[y0 + 100:y0 + 200, 3 * w + 20:3 * w + 140], heat[100:200, 20:140]))
        self.assertGreater(int(np.abs(px[y0 + 8:y0 + 30, 10:120].astype(int) - T._uint8(rows[1]["noisy"])[8:30, 10:120].astype(int)).max()), 0,
                           "the row label must be drawn on the first panel")


# --------------------------------------------------------------------------- #
def reference_loss(model, crit, batch, tbptt):
    """Straight-line implementation of the training loss: two separate streams, ONE graph, history detached at chunk starts."""
    masks = T.frame_masks(batch)
    frames = batch["depth"].shape[1]
    w = crit.weights
    loss, hist_a, hist_b = 0.0, None, None
    for t in range(frames):
        if t > 0 and t % tbptt == 0:
            hist_a, hist_b = hist_a.detach(), hist_b.detach()
        n_a, n_b = batch["noisy_a"][:, t], batch["noisy_b"][:, t]
        normal, depth, albedo, flow = (batch[k][:, t] for k in ("normal", "depth", "albedo", "flow"))
        if t == 0:
            h_a, h_b, mask, prev = n_a, n_b, torch.zeros_like(depth), None
        else:
            h_a, h_b, mask = warp(hist_a, flow), warp(hist_b, flow), masks[t]
            prev = (h_a, h_b, mask)
        p_a = model(T.model_input(n_a, h_a, mask, normal, depth, albedo))
        p_b = model(T.model_input(n_b, h_b, mask, normal, depth, albedo))
        hist_a, hist_b = p_a, p_b
        remod = (albedo, batch["guard"][:, t], CFG["data"]["epsilon"]) if crit.uses_remod else None
        parts = crit(p_a, p_b, n_a, n_b, normal, depth, temporal=prev, remod=remod)
        loss = loss + (w["radiance_l1"] * parts["radiance_l1"] + w["edge_gradient"] * parts["edge_gradient"]) / frames \
            + w["temporal"] * parts["temporal"] / (frames - 1)
        for key in ("radiance_rel_l2", "edge_smooth"):      # optional terms: averaged over the frames like the other radiance / edge terms
            if key in parts:
                loss = loss + w[key] * parts[key] / frames
    return loss


@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestUnroll(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = LuminaRTNet.from_config(CFG["model"])
        torch.nn.init.normal_(self.model.head.weight, std=0.02)   # a zero head would give every other layer a zero gradient
        self.crit = LuminaLoss.from_config(CFG["training"])
        self.batch = crop_batch()

    def grads(self):
        return {n: p.grad.clone() for n, p in self.model.named_parameters()}

    def test_chunked_backward_equals_one_graph_with_the_same_truncation(self):
        loss = reference_loss(self.model, self.crit, self.batch, tbptt=4)
        loss.backward()
        want = self.grads()
        self.model.zero_grad(set_to_none=True)
        stats, preds = T.unroll(self.model, self.batch, self.crit, tbptt=4, train=True, amp=False)
        self.assertEqual(preds, [])
        torch.testing.assert_close(stats["total"], loss.detach(), rtol=1e-4, atol=1e-6)
        got = self.grads()
        for name in want:
            torch.testing.assert_close(got[name], want[name], rtol=1e-3, atol=1e-7, msg=name)
        # the truncation is active: without it (one chunk) the gradients are different
        self.model.zero_grad(set_to_none=True)
        T.unroll(self.model, self.batch, self.crit, tbptt=8, train=True, amp=False)
        full = self.grads()
        worst = max(float((full[n] - want[n]).abs().max() / (want[n].abs().max() + 1e-12)) for n in want)
        self.assertGreater(worst, 1e-3, "tbptt=4 and tbptt=8 must differ")

    def test_loss_terms_use_the_right_frame_counts(self):
        stats, _ = T.unroll(self.model, self.batch, self.crit, tbptt=4, train=False, amp=False)
        w = self.crit.weights
        rebuilt = w["radiance_l1"] * stats["radiance_l1"] + w["edge_gradient"] * stats["edge_gradient"] + w["temporal"] * stats["temporal"]
        torch.testing.assert_close(stats["total"], rebuilt, rtol=1e-5, atol=1e-7)
        self.assertGreater(float(stats["temporal"]), 0.0)

    def test_spatial_only_is_the_frame_0_input_on_every_frame(self):
        with torch.no_grad():
            _, full = T.unroll(self.model, self.batch, None, 4, True, amp=False, keep=True)
            _, spatial = T.unroll(self.model, self.batch, None, 4, False, amp=False, keep=True)
            torch.testing.assert_close(spatial[0], full[0])            # no history at frame 0: the two coincide
            t, b = 5, self.batch
            alone = [self.model(T.model_input(b[k][:, t], b[k][:, t], torch.zeros_like(b["depth"][:, t]), b["normal"][:, t],
                                              b["depth"][:, t], b["albedo"][:, t])) for k in ("noisy_a", "noisy_b")]
            torch.testing.assert_close(spatial[t], torch.cat(alone), rtol=1e-4, atol=1e-5)
            self.assertGreater(float((spatial[t] - full[t]).abs().max()), 1e-3, "history must change the full result")

    def test_stacked_streams_equal_separate_runs(self):
        with torch.no_grad():
            _, both = T.unroll(self.model, self.batch, None, 4, True, amp=False, keep=True)
            swapped = dict(self.batch, noisy_a=self.batch["noisy_b"], noisy_b=self.batch["noisy_a"])
            _, other = T.unroll(self.model, swapped, None, 4, True, amp=False, keep=True)
        for t in range(8):
            a, b = both[t].chunk(2)
            c, d = other[t].chunk(2)
            torch.testing.assert_close(a, d, rtol=1e-4, atol=1e-5)   # stream A does not depend on what stream B holds
            torch.testing.assert_close(b, c, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(CUDA, "CUDA needed")
    def test_fp16_train_step_is_finite_clipped_and_moves_the_weights(self):
        model = LuminaRTNet.from_config(CFG["model"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = torch.amp.GradScaler("cuda")
        batch = crop_batch(size=128, device="cuda")
        before = model.head.weight.detach().clone()
        opt.zero_grad(set_to_none=True)
        stats, _ = T.unroll(model, batch, self.crit, 4, True, scaler=scaler, train=True, amp=True)
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        self.assertTrue(all(bool(torch.isfinite(v)) for v in stats.values()))
        self.assertTrue(bool(torch.isfinite(gnorm)))
        clipped = torch.sqrt(sum(p.grad.float().square().sum() for p in model.parameters() if p.grad is not None))
        self.assertLessEqual(float(clipped), 1.0 + 1e-4)            # the clip really bounds the norm that AdamW sees
        self.assertGreater(float((model.head.weight.detach() - before).abs().max()), 0.0)
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))


    def test_unbiased_loss_chunked_backward_equals_one_graph(self):
        for profile in ("unbiased", "v2"):                               # every enabled term: rel-L2, and for v2 the smoothness prior
            with self.subTest(profile=profile):
                crit = LuminaLoss.from_config({**CFG["training"], **CFG["finetune"][profile]})
                self.model.zero_grad(set_to_none=True)
                loss = reference_loss(self.model, crit, self.batch, tbptt=4)
                loss.backward()
                want = self.grads()
                self.model.zero_grad(set_to_none=True)
                stats, _ = T.unroll(self.model, self.batch, crit, tbptt=4, train=True, amp=False, eps=CFG["data"]["epsilon"])
                torch.testing.assert_close(stats["total"], loss.detach(), rtol=1e-4, atol=1e-6)
                for name, g in self.grads().items():
                    torch.testing.assert_close(g, want[name], rtol=1e-3, atol=1e-7, msg=name)
                self.assertGreater(float(stats["radiance_rel_l2"]), 0.0)
                self.assertEqual(float(stats["edge_smooth"]) > 0.0, crit.uses_smooth)
                rebuilt = sum(w * stats[k] for k, w in crit.weights.items())      # every enabled term is in the reported total
                torch.testing.assert_close(stats["total"], rebuilt, rtol=1e-5, atol=1e-7)
                with self.assertRaises(ValueError):                              # the albedo re-modulation needs the data epsilon
                    T.unroll(self.model, self.batch, crit, tbptt=4, train=False, amp=False)

    @unittest.skipUnless(CUDA, "CUDA needed")
    def test_unbiased_fp16_step_is_finite_on_real_fireflies(self):
        crit = LuminaLoss.from_config({**CFG["training"], **CFG["finetune"]["unbiased"]})
        model = LuminaRTNet.from_config(CFG["model"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        batch = crop_batch(size=128, device="cuda")
        for _ in range(3):                                               # a skipped (overflow) step is fine, NaN weights are not
            opt.zero_grad(set_to_none=True)
            stats, _ = T.unroll(model, batch, crit, 4, True, scaler=scaler, train=True, amp=True, eps=CFG["data"]["epsilon"])
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            self.assertTrue(all(bool(torch.isfinite(v)) for v in stats.values()))
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))


# --------------------------------------------------------------------------- #
class TestRelativeL2(unittest.TestCase):
    def test_converges_to_the_mean_where_l1_converges_to_the_median(self):
        torch.manual_seed(0)
        y = torch.where(torch.rand(20000) < 0.9, torch.zeros(20000), torch.full((20000,), 10.0))   # 1-SPP like: mean 1, median 0

        def fit(loss):
            f = torch.nn.Parameter(torch.tensor(0.5))
            opt = torch.optim.Adam([f], lr=0.02)
            for _ in range(600):
                opt.zero_grad()
                loss(f.expand_as(y)).backward()
                opt.step()
            return float(f)

        self.assertAlmostEqual(fit(lambda f: relative_l2(f, y)), float(y.mean()), delta=0.06)   # unbiased
        self.assertLess(fit(lambda f: (f - y).abs().mean()), 0.15)                                # L1: the median, i.e. too dark

    def test_target_clamp_acts_on_the_target_only(self):
        albedo, guard, eps = torch.ones(1, 3, 4, 4), torch.zeros(1, 3, 4, 4), CFG["data"]["epsilon"]
        demod = lambda c: torch.log1p(torch.full((1, 3, 4, 4), c) / (1.0 + eps))      # linear radiance c -> log-demodulated
        zero = torch.zeros(1, 3, 4, 4)
        grads = []
        for target in (1e6, 100.0):                                                    # a firefly vs the clamp value itself
            pred = torch.full((1, 3, 4, 4), 0.5, requires_grad=True)
            loss = symmetric_relative_l2(pred, pred, zero, demod(target), albedo, guard, eps, clamp=100.0)
            loss.backward()
            grads.append((float(loss), pred.grad.clone()))
        self.assertAlmostEqual(grads[0][0], grads[1][0], places=5)
        torch.testing.assert_close(grads[0][1], grads[1][1])
        self.assertTrue(bool(torch.isfinite(grads[0][1]).all()))
        bright = demod(200.0)                                                          # a prediction ABOVE the clamp keeps its value:
        loss = symmetric_relative_l2(bright, bright, zero, demod(1e6), albedo, guard, eps, clamp=100.0, eps=0.01)
        want = 0.5 * ((200.0 - 100.0) ** 2 / (200.0 ** 2 + 0.01) + 200.0 ** 2 / (200.0 ** 2 + 0.01))   # clamping it too would give 0.5
        self.assertAlmostEqual(float(loss), want, places=3)

    def test_larger_eps_stays_unbiased_and_damps_dark_pixel_fireflies(self):
        torch.manual_seed(0)
        y = torch.where(torch.rand(20000) < 0.9, torch.zeros(20000), torch.full((20000,), 10.0))   # mean 1, median 0
        f = torch.nn.Parameter(torch.tensor(0.5))
        opt = torch.optim.Adam([f], lr=0.02)
        for _ in range(600):
            opt.zero_grad()
            relative_l2(f.expand_as(y), y, eps=0.25).backward()
            opt.step()
        self.assertAlmostEqual(float(f), float(y.mean()), delta=0.06)       # the floor only reweights pixels: still the mean
        got = {}
        for eps in (0.01, 0.25):                                            # a 100 firefly on a 0.1 pixel
            pred, target = torch.full((1,), 0.1, requires_grad=True), torch.full((1,), 100.0)
            loss = relative_l2(pred, target, eps)
            loss.backward()
            got[eps] = (float(loss), float(pred.grad.abs()))
        self.assertAlmostEqual(got[0.01][0], 499000.5, delta=1.0)
        self.assertAlmostEqual(got[0.25][0], 38384.7, delta=1.0)
        self.assertAlmostEqual(got[0.01][1] / got[0.25][1], 13.0, places=3)  # loss and gradient shrink by (0.01 + 0.25) / (0.01 + 0.01)

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_profile_and_the_off_state_of_the_combined_loss(self):
        prof = CFG["finetune"]["unbiased"]
        self.assertEqual((prof["epochs"], prof["learning_rate"], prof["rel_l2_eps"], prof["target_clamp"]), (15, 1e-4, 0.01, 100.0))
        self.assertEqual(prof["loss_weights"], {"radiance_rel_l2": 1.0, "radiance_l1": 0.25, "edge_gradient": 0.25, "temporal": 0.5})
        b, t = crop_batch(), 3
        args = (b["noisy_a"][:, t], b["noisy_b"][:, t] * 0.9, b["noisy_a"][:, t], b["noisy_b"][:, t], b["normal"][:, t], b["depth"][:, t])
        remod = (b["albedo"][:, t], b["guard"][:, t], CFG["data"]["epsilon"])
        off = LuminaLoss.from_config(CFG["training"])                                  # baseline config: unchanged behaviour
        self.assertFalse(off.uses_remod)
        self.assertFalse(off.uses_smooth)
        self.assertEqual(off.weights, {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5})
        self.assertEqual(set(off(*args)), {"total", "radiance_l1", "edge_gradient", "temporal"})
        on = LuminaLoss.from_config({**CFG["training"], **prof})
        self.assertTrue(on.uses_remod)
        self.assertFalse(on.uses_smooth)                                               # the unbiased profile has no smoothness prior
        self.assertEqual((on.target_clamp, on.rel_l2_eps), (100.0, 0.01))
        with self.assertRaises(ValueError):
            on(*args)
        out = on(*args, remod=remod)
        w = on.weights
        want = sum(w[k] * out[k] for k in w)
        torch.testing.assert_close(out["total"], want)
        self.assertGreater(float(out["radiance_rel_l2"]), 0.0)
        v2 = LuminaLoss.from_config({**CFG["training"], **CFG["finetune"]["v2"]})      # v2: higher floor + smoothness prior
        self.assertEqual(v2.weights, {"radiance_l1": 0.05, "edge_gradient": 0.25, "temporal": 0.75, "radiance_rel_l2": 1.0, "edge_smooth": 0.05})
        self.assertEqual((v2.target_clamp, v2.rel_l2_eps, v2.smooth_sigma), (100.0, 0.25, 0.1))
        out = v2(*args, remod=remod)
        torch.testing.assert_close(out["total"], sum(v2.weights[k] * out[k] for k in v2.weights))
        self.assertGreater(float(out["edge_smooth"]), 0.0)


# --------------------------------------------------------------------------- #
class TestNoise2NoisePairing(unittest.TestCase):
    """The Noise2Noise premise: each run's prediction is scored against the OTHER seed's frame, whose noise is independent of its input.
    (Found by tests/mutation_check.py: swapping the pairing in losses.py used to pass every test.)"""

    def test_loss_pairs_each_prediction_with_the_other_seed(self):
        torch.manual_seed(0)
        a, b = torch.rand(1, 3, 12, 12), torch.rand(1, 3, 12, 12)             # the seedA and seedB noisy frames
        normal, depth = torch.zeros(1, 3, 12, 12), torch.full((1, 1, 12, 12), 0.3)
        self.assertEqual(float(symmetric_n2n_l1(b, a, a, b)), 0.0)             # run A predicting frame B and run B predicting frame A: exact
        self.assertGreater(float(symmetric_n2n_l1(a, b, a, b)), 0.2)           # reproducing its OWN seed's noise must NOT score well
        crit = LuminaLoss.from_config(CFG["training"])
        cross, own = crit(b, a, a, b, normal, depth), crit(a, b, a, b, normal, depth)
        self.assertEqual((float(cross["radiance_l1"]), float(cross["edge_gradient"])), (0.0, 0.0))     # both terms pair across the seeds
        self.assertGreater(float(own["radiance_l1"]), 0.2)
        self.assertGreater(float(own["edge_gradient"]), 0.0)

    def test_the_shipped_recipe_pairs_relative_l2_across_the_seeds_and_temporal_within_each_run(self):
        """v2_locked's main term is relative-L2 (weight 1.0): it must score each run against the OTHER seed too. The temporal term
        compares each run with its OWN previous prediction."""
        torch.manual_seed(0)
        a, b = torch.rand(1, 3, 12, 12), torch.rand(1, 3, 12, 12)
        normal, depth, ones = torch.zeros(1, 3, 12, 12), torch.full((1, 1, 12, 12), 0.3), torch.ones(1, 1, 12, 12)
        remod = (torch.full((1, 3, 12, 12), 0.5), torch.zeros(1, 3, 12, 12), CFG["data"]["epsilon"])
        crit = LuminaLoss.from_config({**CFG["training"], **CFG["finetune"]["v2_locked"]})
        self.assertTrue(crit.uses_remod and crit.weights["radiance_rel_l2"] == 1.0)
        cross = crit(b, a, a, b, normal, depth, temporal=(b, a, ones), remod=remod)   # run A predicts frame B, run B frame A
        own = crit(a, b, a, b, normal, depth, temporal=(b, a, ones), remod=remod)     # each run reproduces its own noise
        self.assertEqual((float(cross["radiance_rel_l2"]), float(cross["temporal"])), (0.0, 0.0))
        self.assertGreater(float(own["radiance_rel_l2"]), 0.05)
        self.assertGreater(float(own["temporal"]), 0.1)                               # (b, a) is not (a, b)'s own history

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_unroll_hands_the_loss_the_two_streams_in_order(self):
        calls = []

        class Echo(torch.nn.Module):                                           # the "network" returns its own noisy input channels
            def forward(self, x):
                return x[:, 0:3]

        class Spy:
            weights = {"radiance_l1": 1.0, "edge_gradient": 0.0, "temporal": 0.0}
            uses_remod = False

            def __call__(self, pred_a, pred_b, noisy_a, noisy_b, normal, depth, temporal=None, remod=None):
                calls.append((pred_a, pred_b, noisy_a, noisy_b))
                zero = pred_a.new_zeros(())
                return {"total": zero, "radiance_l1": zero, "edge_gradient": zero, "temporal": zero}

        batch = crop_batch(size=32)
        T.unroll(Echo(), batch, Spy(), tbptt=4, train=False, amp=False)
        self.assertEqual(len(calls), 8)
        for t, (pred_a, pred_b, noisy_a, noisy_b) in enumerate(calls):
            self.assertTrue(torch.equal(noisy_a, batch["noisy_a"][:, t]) and torch.equal(noisy_b, batch["noisy_b"][:, t]), f"frame {t}")
            self.assertTrue(torch.equal(pred_a, noisy_a) and torch.equal(pred_b, noisy_b), f"stream A / B outputs, frame {t}")   # the echo of each own input


# --------------------------------------------------------------------------- #
class TestEdgeSmoothness(unittest.TestCase):
    def setUp(self):
        self.normal = torch.zeros(1, 3, 16, 16)
        self.normal[:, 2] = 1.0                                   # a flat wall facing the camera
        self.depth = torch.full((1, 1, 16, 16), 0.3)

    def test_ripples_on_a_flat_surface_are_penalised_and_extrema_are_pushed_down(self):
        self.assertEqual(float(edge_aware_smoothness_loss(torch.zeros(1, 3, 16, 16), self.normal, self.depth)), 0.0)
        bump = torch.zeros(1, 3, 16, 16)
        bump[..., 8, 8] = 0.05
        bump.requires_grad_(True)
        loss = edge_aware_smoothness_loss(bump, self.normal, self.depth)
        loss.backward()
        self.assertGreater(float(loss), 0.0)
        self.assertGreater(float(bump.grad[0, 0, 8, 8]), 0.0)                       # gradient descent lowers the extremum
        torch.testing.assert_close(bump.grad[0, :, 8, 8], bump.grad[0, 0, 8, 8].expand(3))   # every colour channel alike

    def test_geometry_edges_stop_the_smoothing(self):
        step = torch.zeros(1, 3, 16, 16)
        step[..., 8:] = 0.05
        plain = float(edge_aware_smoothness_loss(step, self.normal, self.depth, sigma_r=None))
        crease = self.normal.clone()
        crease[..., 8:] = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)             # the wall turns 90 degrees at x = 8
        self.assertLess(float(edge_aware_smoothness_loss(step, crease, self.depth, sigma_r=None)), 0.01 * plain)
        jump = self.depth.clone()
        jump[..., 8:] = 0.6                                                         # a silhouette
        self.assertLess(float(edge_aware_smoothness_loss(step, self.normal, jump, sigma_r=None)), 0.01 * plain)

    def test_range_guide_protects_steep_steps_but_not_shallow_ripples(self):
        steep = torch.zeros(1, 3, 16, 16)
        steep[..., 8:] = 1.0                                                        # e.g. a shadow edge or a mirror reflection edge
        ripple = torch.zeros(1, 3, 16, 16)
        ripple[..., ::2] = 0.01                                                     # mottling
        for img, low, high in ((steep, 0.0, 0.01), (ripple, 0.8, 1.0)):
            guided = edge_aware_smoothness_loss(img, self.normal, self.depth, sigma_r=0.1)
            plain = edge_aware_smoothness_loss(img, self.normal, self.depth, sigma_r=None)
            self.assertTrue(low <= float(guided / plain) <= high, (float(guided / plain), low, high))


# --------------------------------------------------------------------------- #
class TestGradientAccumulation(unittest.TestCase):
    def test_window_sizes(self):
        self.assertEqual(T.window_sizes(45, 4), [4] * 11 + [1])           # 180 sequences / batch 4 = 45 micro-batches
        self.assertEqual(sum(T.window_sizes(45, 4)), 45)
        self.assertEqual(T.window_sizes(8, 4), [4, 4])
        self.assertEqual(T.window_sizes(3, 1), [1, 1, 1])
        self.assertEqual(T.window_sizes(2, 4), [2])

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_accumulated_gradients_equal_one_effective_batch_including_the_partial_window(self):
        torch.manual_seed(0)
        model = LuminaRTNet.from_config(CFG["model"])
        torch.nn.init.normal_(model.head.weight, std=0.02)
        crit = LuminaLoss.from_config({**CFG["training"], **CFG["finetune"]["v2"]})
        eps = CFG["data"]["epsilon"]
        micro = [crop_batch(i % 3, size=48, corners=((20 + 17 * i, 30 + 11 * i),)) for i in range(5)]   # five 1-sequence micro-batches
        grads = lambda: {n: p.grad.clone() for n, p in model.named_parameters()}
        starts = [sum(T.window_sizes(5, 4)[:k]) for k in range(len(T.window_sizes(5, 4)))]
        self.assertEqual((starts, T.window_sizes(5, 4)), ([0, 4], [4, 1]))     # a full window of 4, then a trailing window of 1
        for start, win in zip(starts, T.window_sizes(5, 4)):
            model.zero_grad(set_to_none=True)
            for mb in micro[start:start + win]:                                # accumulation: scale 1 / window size per micro-batch
                T.unroll(model, mb, crit, tbptt=4, train=True, amp=False, eps=eps, grad_scale=1.0 / win)
            got = grads()
            model.zero_grad(set_to_none=True)
            stacked = {k: torch.cat([mb[k] for mb in micro[start:start + win]]) for k in micro[0]}   # the effective batch in one pass
            T.unroll(model, stacked, crit, tbptt=4, train=True, amp=False, eps=eps)
            for name, g in grads().items():
                torch.testing.assert_close(got[name], g, rtol=1e-3, atol=1e-7, msg=f"window of {win}: {name}")

    def test_optimizer_step_clips_the_global_norm_and_reports_the_norm_before_clipping(self):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)                   # pass-through: the clipping logic is what is tested
        model(torch.randn(8, 4) * 50).square().mean().backward()
        before = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
        gnorm = T.optimizer_step(model, opt, scaler, 1.0)
        after = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
        self.assertGreater(before, 10.0)
        self.assertAlmostEqual(gnorm / before, 1.0, places=4)
        self.assertLessEqual(after, 1.0 + 1e-4)

    def test_optimizer_step_unscales_before_it_clips(self):
        """fp16 training: the norm must be measured and clipped on the TRUE gradient, i.e. after GradScaler.unscale_."""
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 3)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)                     # lr 0: only the gradients are inspected
        scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)                # an ENABLED scaler: gradients arrive 1024x too large
        loss = model(torch.randn(8, 4) * 50).square().mean()
        true_norm = float(torch.sqrt(sum(g.square().sum() for g in torch.autograd.grad(loss, list(model.parameters()), retain_graph=True))))
        scaler.scale(loss).backward()
        gnorm = T.optimizer_step(model, opt, scaler, 1.0)
        after = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
        self.assertGreater(true_norm, 10.0)
        self.assertAlmostEqual(gnorm / true_norm, 1.0, places=4)              # clipping first would report 1024x the norm ...
        self.assertAlmostEqual(after, 1.0, places=3)                          # ... and leave the true gradient at 1/1024 of the clip


# --------------------------------------------------------------------------- #
class TestProfiles(unittest.TestCase):
    def test_default_run_is_unchanged(self):
        args, cfg = T.parse_args([])
        self.assertEqual((args.epochs, args.lr, args.batch_size, args.accum_steps, args.workers, args.finetune_from, args.profile),
                         (60, 3e-4, 4, 1, 4, None, None))
        self.assertEqual(cfg["training"]["loss_weights"], {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5})

    def test_unbiased_profile_is_intact(self):
        args, cfg = T.parse_args(["--tag", "unbiased", "--finetune-from", "checkpoints/last.pt"])
        self.assertEqual((args.epochs, args.lr, args.accum_steps, args.profile), (15, 1e-4, 1, "unbiased"))
        tc = cfg["training"]
        self.assertEqual((tc["rel_l2_eps"], tc["target_clamp"]), (0.01, 100.0))
        self.assertEqual(tc["loss_weights"], {"radiance_rel_l2": 1.0, "radiance_l1": 0.25, "edge_gradient": 0.25, "temporal": 0.5})

    def test_v2_profile_and_the_cli_overrides(self):
        args, cfg = T.parse_args(["--tag", "v2"])
        self.assertEqual((args.epochs, args.lr, args.batch_size, args.workers, args.accum_steps, args.finetune_from, args.profile),
                         (20, 5e-5, 4, 4, 4, "checkpoints/best_unbiased.pt", "v2"))
        tc = cfg["training"]
        self.assertEqual((tc["rel_l2_eps"], tc["target_clamp"], tc["smooth_sigma"]), (0.25, 100.0, 0.1))
        self.assertEqual(tc["loss_weights"], {"radiance_rel_l2": 1.0, "radiance_l1": 0.05, "edge_gradient": 0.25, "edge_smooth": 0.05, "temporal": 0.75})
        chk, _ = T.parse_args(["--tag", "v2_check", "--profile", "v2", "--epochs", "1"])    # scratch tag, v2 settings
        self.assertEqual((chk.tag, chk.profile, chk.epochs, chk.accum_steps, chk.finetune_from), ("v2_check", "v2", 1, 4, "checkpoints/best_unbiased.pt"))
        over, cfg2 = T.parse_args(["--tag", "v2", "--finetune-from", "x.pt", "--accum-steps", "2", "--rel-l2-eps", "0.1",
                                   "--loss-weight", "edge_smooth=0.2", "--loss-weight", "temporal=1"])
        tc2 = cfg2["training"]
        self.assertEqual((over.finetune_from, over.accum_steps, tc2["rel_l2_eps"]), ("x.pt", 2, 0.1))
        self.assertEqual((tc2["loss_weights"]["edge_smooth"], tc2["loss_weights"]["temporal"], tc2["loss_weights"]["radiance_l1"]), (0.2, 1.0, 0.05))
        self.assertIsNone(T.parse_args(["--tag", "v2", "--resume"])[0].finetune_from)       # a resume never restarts from the profile's checkpoint

    def test_bad_arguments_are_rejected(self):
        for argv in (["--profile", "nosuch"], ["--tag", "v2", "--loss-weight", "bogus=1"], ["--tag", "v2", "--loss-weight", "edge_smooth"],
                     ["--accum-steps", "0"], ["--finetune-from", "x.pt"], ["--tag", "bad tag"],
                     ["--tag", "v2", "--finetune-from", "x.pt", "--resume"],
                     ["--loss-weight", "temporal=abc"], ["--loss-weight", "temporal=nan"], ["--loss-weight", "temporal=-1"],
                     ["--tbptt", "0"], ["--epochs", "0"], ["--batch-size", "0"], ["--workers", "-1"],
                     ["--profile", "v2"]):                                     # a profile with init_from fine-tunes: it needs a --tag
            with self.subTest(argv=argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                T.parse_args(argv)

    def test_a_profile_must_list_every_base_loss_term(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
            cfg["finetune"]["partial"] = {"loss_weights": {"radiance_l1": 1.0}}   # replaces the whole dict: edge / temporal would vanish
            path = Path(d) / "cfg.yaml"
            path.write_text(yaml.safe_dump(cfg))
            err = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
                T.parse_args(["--config", str(path), "--tag", "partial"])
            self.assertIn("edge_gradient", err.getvalue())


# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = LuminaDataset("val")
        ds.dirs = ds.dirs[:2]
        cls.loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
        cls.model = LuminaRTNet.from_config(CFG["model"]).to(DEVICE)      # untrained: head 0 -> output = M * history + (1 - M) * noisy
        cls.crit = LuminaLoss.from_config(CFG["training"])
        cls.metrics, cls.rows = T.validate(cls.model, cls.crit, cls.loader, torch.device(DEVICE), CFG["data"]["epsilon"], 4, CUDA,
                                           grid_scenes={0, 1}, grid_frames=(0, 7))

    def test_every_frame_of_every_variant_is_scored_against_its_own_reference(self):
        for v in self.metrics["variants"].values():
            self.assertEqual(len(v["psnr_frame"]), 8)
            self.assertTrue(all(np.isfinite(v["psnr_frame"])) and all(np.isfinite(v["ssim_frame"])))
        self.assertEqual([r["key"] for r in self.rows], [(0, 0), (0, 7), (1, 0), (1, 7)])

    def test_untrained_spatial_only_is_exactly_the_noisy_input(self):
        v = self.metrics["variants"]
        for t in range(8):                      # head 0: output = noisy, so the whole display / metric chain must agree
            self.assertAlmostEqual(v["spatial"]["psnr_frame"][t], v["noisy"]["psnr_frame"][t], delta=0.02)
            self.assertAlmostEqual(v["spatial"]["ssim_frame"][t], v["noisy"]["ssim_frame"][t], delta=2e-3)
        self.assertAlmostEqual(v["full"]["psnr_frame"][0], v["noisy"]["psnr_frame"][0], delta=0.02)   # no history at frame 0

    def test_motion_warped_history_improves_on_the_true_reference_from_frame_1_on(self):
        """Even untrained, blending in the reprojected previous frame must beat the 1-SPP input: this fails if the warp
        direction / mask is wrong, because the history would then be misaligned with the reference."""
        v = self.metrics["variants"]
        for t in range(1, 8):
            self.assertGreater(v["full"]["psnr_frame"][t], v["noisy"]["psnr_frame"][t] + 0.2, f"frame {t}")
        self.assertLess(v["full"]["flicker"], v["noisy"]["flicker"])


# --------------------------------------------------------------------------- #
class TestValidationMetricValues(unittest.TestCase):
    """Exact bias / flicker values on a synthetic 3-frame clip whose answers are known (the README's headline metrics)."""

    class _Set:
        seq_len, dirs = 3, [Path("stub_0000")]

        def __len__(self):
            return 1

    def test_bias_and_flicker_on_a_known_clip(self):
        eps, h = CFG["data"]["epsilon"], 16
        logs = (0.2, 0.7, 0.2)                                                  # static geometry, the noisy log value jumps at t = 1
        noisy = torch.stack([torch.full((3, h, h), v) for v in logs])[None]     # [1, T, 3, H, W]
        albedo, guard = torch.ones(1, 3, 3, h, h), torch.zeros(1, 3, 3, h, h)
        normal = torch.zeros(1, 3, 3, h, h)
        normal[:, :, 2] = 1.0
        ref = remodulate(torch.full((3, h, h), 0.2), albedo[0, 0], guard[0, 0], eps)   # every frame's reference = the 0.2 frame
        batch = {"noisy_a": noisy, "noisy_b": noisy.clone(), "albedo": albedo, "guard": guard, "normal": normal,
                 "depth": torch.full((1, 3, 1, h, h), 0.4), "flow": torch.zeros(1, 3, 2, h, h),
                 "refs": ref.expand(1, 3, 3, h, h).clone(), "ref_valid": torch.ones(1, 3, dtype=torch.bool)}
        loader = type("Loader", (), {"dataset": self._Set(), "__iter__": lambda s: iter([batch])})()
        model = LuminaRTNet.from_config(CFG["model"])                           # untrained: out = M * history + (1 - M) * noisy
        metrics, _ = T.validate(model, LuminaLoss.from_config(CFG["training"]), loader, torch.device("cpu"), eps, 4, False)
        v = metrics["variants"]
        exposure = T.exposure_from_reference(ref[None])
        shown = lambda x: float(T.display(remodulate(torch.full((1, 3, h, h), x), albedo[:, 0], guard[:, 0], eps), exposure).mean())
        jump = shown(0.7) - shown(0.2)
        self.assertGreater(jump, 0.05)
        self.assertAlmostEqual(v["noisy"]["bias"], jump / 3, places=5)         # brighter than the reference: positive, 1 of 3 frames
        self.assertAlmostEqual(v["spatial"]["bias"], jump / 3, places=5)       # untrained spatial-only = the noisy input
        self.assertAlmostEqual(v["full"]["bias"], 0.0, places=6)               # mask 1: the history (0.2) replaces the jump
        self.assertAlmostEqual(v["noisy"]["flicker"], 0.5, places=4)           # |0.7 - 0.2| at t = 1 and t = 2, mean over T - 1 frames
        self.assertAlmostEqual(v["spatial"]["flicker"], 0.5, places=4)
        self.assertAlmostEqual(v["full"]["flicker"], 0.0, places=6)

    def test_a_nan_metric_is_not_skipped_but_frames_without_a_reference_are(self):
        x = torch.tensor([[20.0, float("nan")], [30.0, 99.0]], dtype=torch.float64)
        self.assertTrue(np.isnan(T._ref_mean(x, torch.tensor([[True, True], [True, False]]))))   # a scored NaN frame poisons the mean
        self.assertEqual(T._ref_mean(x, torch.tensor([[True, False], [True, False]])), 25.0)     # unscored frames are left out
        self.assertTrue(np.isnan(T._ref_mean(x, torch.zeros(2, 2, dtype=torch.bool))))          # nothing scored: NaN, not 0


# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestValidationReferences(unittest.TestCase):
    def test_every_frame_has_a_reference_aligned_with_its_frame(self):
        eps = CFG["data"]["epsilon"]
        pool = lambda x, k=8: x.reshape(3, 512 // k, k, 512 // k, k).mean((2, 4))
        for i in (0, 9, 19):
            s = val_seq(i)
            self.assertEqual(tuple(s["refs"].shape), (8, 3, 512, 512))
            self.assertTrue(bool(s["ref_valid"].all()))
            self.assertTrue(torch.equal(s["refs"][0], s["ref"]))
            self.assertTrue(bool(torch.isfinite(s["refs"]).all()))
            refs = [pool(r / (1 + r)) for r in s["refs"]]
            for t in range(8):                 # the 2-SPP average of the pair is only used to find which reference it matches
                lin = sum(remodulate(s[k][t], s["albedo"][t], s["guard"][t], eps) for k in ("noisy_a", "noisy_b")) / 2
                noisy = pool(lin / (1 + lin))
                err = [float((noisy - r).square().mean()) for r in refs]
                self.assertEqual(int(np.argmin(err)), t, f"val {i}: the 1-SPP frame {t} matches reference {int(np.argmin(err))}")

    def test_crops_and_flips_keep_references_in_step(self):
        s = val_seq(0)
        c = transform(s, top=37, left=101, size=256, hflip=True, rot=1)
        self.assertEqual(tuple(c["refs"].shape), (8, 3, 256, 256))
        self.assertTrue(torch.equal(c["refs"][0], c["ref"]))
        self.assertTrue(torch.equal(c["ref_valid"], s["ref_valid"]))


# --------------------------------------------------------------------------- #
class TestCheckpoint(unittest.TestCase):
    @staticmethod
    def build():
        model = torch.nn.Linear(4, 3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
        return model, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10), torch.amp.GradScaler("cuda", enabled=CUDA)

    @staticmethod
    def step(model, opt, scaler, x):
        opt.zero_grad()
        scaler.scale(model(x).square().mean()).backward()
        scaler.step(opt)
        scaler.update()

    def test_round_trip_restores_every_piece_and_resumes_identically(self):
        torch.manual_seed(0)
        model, opt, sched, scaler = self.build()
        for _ in range(3):
            self.step(model, opt, scaler, torch.randn(8, 4))
        sched.step()
        sched.step()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ckpt" / "last.pt"
            T.save_checkpoint(path, {"epoch": 2, "best_psnr": 21.5, "model": model.state_dict(), "optimizer": opt.state_dict(),
                                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                                     "rng": {"cpu": torch.get_rng_state(), "cuda": []}})
            self.assertEqual([p.name for p in path.parent.iterdir()], ["last.pt"], "the temporary file must be renamed away")
            nxt_expected = torch.rand(3)                  # the first draw after the save point
            nxt = torch.randn(8, 4)
            self.step(model, opt, scaler, nxt)
            sched.step()

            model2, opt2, sched2, scaler2 = self.build()
            state = T.load_checkpoint(path, model2, opt2, sched2, scaler2)
            self.assertEqual((state["epoch"], state["best_psnr"]), (2, 21.5))
            self.assertTrue(torch.equal(torch.rand(3), nxt_expected), "the RNG state must be restored")
            self.step(model2, opt2, scaler2, nxt)
            sched2.step()
        for (n, a), (_, b) in zip(model.state_dict().items(), model2.state_dict().items()):
            self.assertTrue(torch.equal(a, b), n)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            for pa, pb in zip(opt.state.values(), opt2.state.values()):
                self.assertTrue(torch.equal(pa[key], pb[key]), key)
        self.assertEqual(sched.last_epoch, sched2.last_epoch)
        self.assertEqual(sched.get_last_lr(), sched2.get_last_lr())


# --------------------------------------------------------------------------- #
@unittest.skipUnless(CUDA, "CUDA needed")
class TestTrainCommandLine(unittest.TestCase):
    def run_train(self, tmp, *extra):
        cmd = [sys.executable, str(ROOT / "src" / "train.py"), "--ckpt-dir", str(tmp / "ckpt"), "--log-dir", str(tmp / "runs"),
               "--limit-train", "4", "--limit-val", "2", "--batch-size", "2", "--epochs", "2", "--workers", "2", *extra]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_stop_after_refuse_to_clobber_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            first = self.run_train(tmp, "--stop-after", "1")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("stopped after 1 epoch(s)", first.stdout)
            state = torch.load(tmp / "ckpt" / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], 1)
            self.assertTrue((tmp / "ckpt" / "best.pt").exists())
            self.assertTrue((tmp / "runs" / "val_grids" / "epoch_001.png").exists())
            self.assertTrue(any((tmp / "runs").glob("events.out.tfevents.*")))

            clobber = self.run_train(tmp)
            self.assertNotEqual(clobber.returncode, 0)
            self.assertIn("--resume", clobber.stdout + clobber.stderr)

            wrong = self.run_train(tmp, "--resume", "--epochs", "3")   # the checkpoint holds a 2-epoch cosine schedule
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn("2-epoch cosine schedule", wrong.stdout + wrong.stderr)
            self.assertEqual(torch.load(tmp / "ckpt" / "last.pt", map_location="cpu", weights_only=True)["epoch"], 1)

            other = self.run_train(tmp, "--resume", str(tmp / "ckpt" / "last.pt"), "--tag", "other")   # another run's checkpoint
            self.assertNotEqual(other.returncode, 0)
            self.assertIn("belongs to the untagged base run", other.stdout + other.stderr)
            self.assertFalse((tmp / "ckpt" / "last_other.pt").exists())

            # best.pt is written before last.pt: a crash between the two leaves best.pt with the newer record, which a resumed run
            # must respect (here: a record no epoch can beat, so best.pt must stay byte-identical)
            best_state = torch.load(tmp / "ckpt" / "best.pt", map_location="cpu", weights_only=True)
            T.save_checkpoint(tmp / "ckpt" / "best.pt", {**best_state, "best_psnr": 99.0})
            best_bytes = (tmp / "ckpt" / "best.pt").read_bytes()

            second = self.run_train(tmp, "--resume")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("resumed", second.stdout)
            self.assertIn("best val PSNR 99.00 dB", second.stdout)
            self.assertEqual((tmp / "ckpt" / "best.pt").read_bytes(), best_bytes)
            state2 = torch.load(tmp / "ckpt" / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual((state2["epoch"], state2["best_psnr"]), (2, 99.0))
            self.assertEqual(state2["scheduler"]["last_epoch"], 2)
            self.assertTrue((tmp / "runs" / "val_grids" / "epoch_002.png").exists())
            lines = second.stdout.strip().splitlines()
            print("\n" + "\n".join(line[:170] for line in lines[max(i for i, s in enumerate(lines) if s.startswith("epoch ")):]))

            # fine-tune: needs a tag, is not a resume, writes only tagged files and never touches the source run
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            src, best = tmp / "ckpt" / "last.pt", tmp / "ckpt" / "best.pt"
            before = (sha(src), sha(best))
            no_tag = self.run_train(tmp, "--finetune-from", str(src))
            self.assertNotEqual(no_tag.returncode, 0)
            self.assertIn("--tag", no_tag.stdout + no_tag.stderr)
            both = self.run_train(tmp, "--finetune-from", str(src), "--tag", "unbiased", "--resume")
            self.assertNotEqual(both.returncode, 0)
            ft = self.run_train(tmp, "--finetune-from", str(src), "--tag", "unbiased", "--epochs", "1")
            self.assertEqual(ft.returncode, 0, ft.stdout + ft.stderr)
            self.assertIn("fine-tuning from", ft.stdout)
            self.assertIn("rel-L2", ft.stdout)
            state = torch.load(tmp / "ckpt" / "last_unbiased.pt", map_location="cpu", weights_only=True)
            self.assertEqual((state["epoch"], state["args"]["tag"], state["scheduler"]["T_max"]), (1, "unbiased", 1))
            self.assertEqual(state["scheduler"]["base_lrs"], [1e-4])
            self.assertEqual(state["loss_weights"], {"radiance_l1": 0.25, "edge_gradient": 0.25, "temporal": 0.5, "radiance_rel_l2": 1.0})
            self.assertTrue((tmp / "ckpt" / "best_unbiased.pt").exists())
            self.assertEqual((sha(src), sha(best)), before, "the source run's checkpoints must stay byte-identical")
            self.assertEqual(sorted(p.name for p in (tmp / "ckpt").iterdir()), ["best.pt", "best_unbiased.pt", "last.pt", "last_unbiased.pt"])
            again = self.run_train(tmp, "--finetune-from", str(src), "--tag", "unbiased", "--epochs", "1")   # guard on the tagged outputs
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("--overwrite", again.stdout + again.stderr)
            lines = ft.stdout.strip().splitlines()
            print("\n" + "\n".join(line[:170] for line in lines[max(i for i, s in enumerate(lines) if s.startswith("epoch ")):][:3]))

            # v2 profile with gradient accumulation: 3 micro-batches of 2 sequences, windows of [2, 1] -> 2 optimizer steps
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            tb = tmp / "runs_v2"
            v2 = self.run_train(tmp, "--finetune-from", str(src), "--tag", "v2", "--epochs", "1", "--accum-steps", "2",
                                "--limit-train", "6", "--log-dir", str(tb))
            self.assertEqual(v2.returncode, 0, v2.stdout + v2.stderr)
            self.assertIn("effective batch 4", v2.stdout)
            self.assertIn("of 2 optimizer steps", v2.stdout)
            self.assertIn("smooth ", v2.stdout)
            state = torch.load(tmp / "ckpt" / "last_v2.pt", map_location="cpu", weights_only=True)
            self.assertEqual((state["epoch"], state["args"]["accum_steps"], state["args"]["profile"]), (1, 2, "v2"))
            self.assertEqual(state["scheduler"]["base_lrs"], [5e-5])
            self.assertEqual((state["loss_weights"]["edge_smooth"], state["loss_weights"]["radiance_l1"], state["loss_weights"]["temporal"]),
                             (0.05, 0.05, 0.75))
            self.assertEqual(state["loss_cfg"], {"target_clamp": 100.0, "rel_l2_eps": 0.25, "smooth_sigma": 0.1})
            ea = EventAccumulator(str(tb), size_guidance={"scalars": 0})
            ea.Reload()
            self.assertEqual([e.step for e in ea.Scalars("train/loss")], [0, 1, 2])           # one loss per micro-batch ...
            self.assertEqual([e.step for e in ea.Scalars("train/loss_scale")], [1, 2])        # ... one scale per optimizer step, same x axis
            self.assertTrue({e.step for e in ea.Scalars("train/grad_norm")} <= {1, 2})        # (a skipped fp16 step logs no norm)
            self.assertEqual((sha(src), sha(best)), before, "the source run's checkpoints must stay byte-identical")

    def test_a_fresh_run_never_overwrites_an_existing_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            best = tmp / "ckpt" / "best_x.pt"                                  # e.g. last_x.pt deleted, best_x.pt kept
            T.save_checkpoint(best, {"epoch": 3, "best_psnr": 30.0})
            before = best.read_bytes()
            run = self.run_train(tmp, "--tag", "x")
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("--overwrite", run.stdout + run.stderr)
            self.assertEqual(best.read_bytes(), before)
            self.assertEqual([p.name for p in (tmp / "ckpt").iterdir()], ["best_x.pt"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
