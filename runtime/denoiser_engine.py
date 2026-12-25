"""LuminaRT Phase 5 runtime: the denoiser engine (ONNX Runtime CUDA, FP16, persistent recurrent history).

Per frame, everything outside the ONNX graph runs on PyTorch CUDA tensors; the graph input is bound with IOBinding:
  1. demodulation        noisy_log = log1p(max(C / (A_safe + eps), 0)), A_safe = 1 where albedo < 0.01            dataset.log_demod
  2. motion warp + mask  history, mask = warping.reproject(previous output, depth, normal, previous depth / normal, flow): one sampling
                         grid, one grid_sample for history, depth and normal (bit-identical to warp() + disocclusion_mask())
                         Frame 0, after reset_history(), a sequence switch, a seek / skipped frame, or Spatial-Only mode: history =
                         noisy_log and mask = 0, i.e. exactly the t = 0 input the network was trained on (training/validation do
                         the same: train.unroll)
  3. pack                features = [noisy_log 3 | history 3 | mask 1 | normal 3 | depth 1 | albedo 3]  fp16 [1, 14, H, W]
  4. ONNX Runtime        run_with_iobinding on CUDAExecutionProvider, fp16 [1, 14, H, W] -> fp16 [1, 3, H, W];
                         torch.cuda.synchronize() before AND after, so PyTorch's stream and ORT's stream never race
  5. remodulation        linear radiance = expm1(out) * (A_safe + eps)                                             dataset.remodulate

Input conventions (identical to training, see dataset.py): noisy / ref = linear radiance, albedo = DiffCol + GlossCol, normal = unit
view-space normal in the image frame (+X right, +Y down, +Z towards the camera; world normals rotated with meta.json's
camera_world_to_view), depth = clamp(Z, 0, 30) / 30 (sky = 1), flow = pixels to the previous frame (prev_dx, -prev_dy).

Upload: only the five tensors the network needs are copied to the GPU (noisy, albedo, normal, depth, flow; never the reference or the second
seed), and Sequence keeps its cached frames in pinned (page-locked) memory, so the copies run asynchronously at full PCIe speed.

The default graph is checkpoints/luminart_512_fp16.onnx (512 x 512, +0.55 GB VRAM). A larger graph (e.g. the 720p one, +1.1 GB) can be
selected with onnx_path=: the 512 x 512 frame is then mirror-tiled up to the graph size and the result cropped back (the tiling only
changes pixels near the frame border; it exists to measure / demo the cost of the larger graph with the 512 x 512 data). The 1080p
graph alone needs ~4.4 GB of the 6 GB card and may not fit next to PyTorch and OpenGL.

Usage (project root):
    RT\\Scripts\\python.exe runtime\\denoiser_engine.py --smoke                      # real validation sequence seq_0019 end to end
    RT\\Scripts\\python.exe runtime\\denoiser_engine.py --smoke --sequences all      # all 20 sequences vs best_v2.pt (26.96 dB / 0.644)
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch  # MUST come before onnxruntime: on Windows ORT then binds to torch's CUDA 12 / cuDNN 9 DLLs
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import log_demod, remodulate, world_to_image_normal  # noqa: E402  (also puts data_gen on sys.path)
from verify_exr import DEPTH_FAR, load_exr, load_noisy  # noqa: E402
from warping import blender_vector_to_flow, reproject  # noqa: E402

DEFAULT_ONNX = ROOT / "checkpoints" / "luminart_512_fp16.onnx"
IN_NAME, OUT_NAME = "features", "denoised_log"
TORCH_DT = {"tensor(float16)": torch.float16, "tensor(float)": torch.float32}
NP_DT = {"tensor(float16)": np.float16, "tensor(float)": np.float32}
STAGES = ("upload", "demod", "warp_mask", "pack", "denoise", "remod")
INPUT_FIELDS = ("noisy", "albedo", "normal", "depth", "flow")  # what the denoiser reads; ref / noisy_b are for evaluation only


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    """One raw frame (CPU or CUDA tensors): what a renderer would hand to the denoiser."""
    noisy: torch.Tensor                  # [3, H, W] linear 1-SPP radiance
    albedo: torch.Tensor                 # [3, H, W]
    normal: torch.Tensor                 # [3, H, W] unit view-space normal, image frame; zeros on sky
    depth: torch.Tensor                  # [1, H, W] clamp(Z, 0, 30) / 30
    flow: torch.Tensor                   # [2, H, W] pixels to the previous frame
    index: int = 0
    seq: str = ""
    ref: torch.Tensor | None = None      # [3, H, W] 512-SPP linear radiance (validation sequences only)
    noisy_b: torch.Tensor | None = None  # the second, independent 1-SPP render (evaluation)

    def to(self, device, *, inputs_only=False):
        """A copy on `device` (asynchronous from pinned memory to a GPU). inputs_only: just the INPUT_FIELDS, ref / noisy_b become None."""
        async_ok = torch.device(device).type == "cuda"  # a non-blocking copy TO the host could be read before it has landed
        move = lambda t: None if t is None else t.to(device, non_blocking=async_ok)
        return replace(self, **{k: move(getattr(self, k)) for k in INPUT_FIELDS},
                       ref=None if inputs_only else move(self.ref), noisy_b=None if inputs_only else move(self.noisy_b))

    def pin_memory(self):
        """Page-locked CPU copies (made once, when a frame is cached): uploads then run at full PCIe speed and asynchronously."""
        pin = lambda t: t if t is None or t.is_cuda or t.is_pinned() else t.pin_memory()
        return replace(self, **{k: pin(getattr(self, k)) for k in (*INPUT_FIELDS, "ref", "noisy_b")})

    def with_seed(self, seed):
        return replace(self, noisy=self.noisy_b) if seed == "B" else self


def _chw(a):
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def load_frame(seq_dir, meta, t, *, with_ref=True, with_b=False):
    """Decode frame t of a sequence directory into raw CPU tensors, with the very same conversions as dataset.LuminaDataset."""
    seq_dir = Path(seq_dir)
    a = load_exr(seq_dir / f"frame_{t:04d}_seedA.exr")
    frame = Frame(noisy=_chw(a["noisy"]), albedo=_chw(a["albedo"]),
                  normal=_chw(world_to_image_normal(a["normal"], meta["camera_world_to_view"][t])),
                  depth=_chw(np.clip(a["depth"], 0.0, DEPTH_FAR) / DEPTH_FAR), flow=blender_vector_to_flow(_chw(a["vector"])),
                  index=t, seq=seq_dir.name)
    if with_b:
        frame.noisy_b = _chw(load_noisy(seq_dir / f"frame_{t:04d}_seedB.exr"))
    ref = seq_dir / f"frame_{t:04d}_ref.exr"
    if with_ref and ref.exists():
        frame.ref = _chw(load_noisy(ref))
    return frame


class Sequence:
    """The active sequence only: frames are decoded one by one (optionally in a background thread) and cached in pinned memory when CUDA
    is available, ~15 MB per frame (~18 MB with the second seed)."""

    def __init__(self, seq_dir, *, with_ref=True, with_b=False):
        self.dir, self.with_ref, self.with_b = Path(seq_dir), with_ref, with_b
        self.name = self.dir.name
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.n = int(self.meta["seq_len"])
        self._frames, self._lock, self._thread, self.error = {}, threading.Lock(), None, None

    def loaded(self):
        with self._lock:
            return len(self._frames)

    def ready(self, t):
        with self._lock:
            return t in self._frames

    def frame(self, t, seed="A"):
        with self._lock:
            fr = self._frames.get(t)
        if fr is None:
            fr = load_frame(self.dir, self.meta, t, with_ref=self.with_ref, with_b=self.with_b)
            if torch.cuda.is_available():
                fr = fr.pin_memory()
            with self._lock:
                self._frames[t] = fr
        return fr.with_seed(seed)

    def load_all(self):
        for t in range(self.n):
            self.frame(t)
        return self

    def start_background(self):
        def work():
            try:
                self.load_all()
            except Exception as exc:  # noqa: BLE001 - surfaced in the UI instead of dying silently in the thread
                self.error = f"{type(exc).__name__}: {exc}"
        self._thread = threading.Thread(target=work, name=f"load-{self.name}", daemon=True)
        self._thread.start()
        return self


def list_sequences(dataset_dir=None, split="val"):
    root = Path(dataset_dir) if dataset_dir else ROOT / yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]["dataset_dir"]
    root = root if root.is_absolute() else ROOT / root
    return sorted((root / split).glob("seq_*"))


# --------------------------------------------------------------------------- #
# onnxruntime session / VRAM
# --------------------------------------------------------------------------- #
def make_session(path, *, nhwc=True):
    """CUDAExecutionProvider session (same options as src/export_onnx.make_session, HEURISTIC conv search: same speed, no startup search)."""
    import onnxruntime as ort  # after `import torch` above
    ort.set_default_logger_severity(4)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))  # a no-op once torch is imported
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")  # every node on the GPU, or the session fails loudly
    cuda = {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC", "prefer_nhwc": int(nhwc)}
    sess = ort.InferenceSession(str(path), options, providers=[("CUDAExecutionProvider", cuda)])
    providers = sess.get_providers()
    if "CUDAExecutionProvider" not in providers or providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDAExecutionProvider is NOT active (session providers: {providers}); refusing to run on the CPU. torch must be "
                           "imported before onnxruntime and onnxruntime-gpu must be the pinned 1.26.0 (CUDA 12.4).")
    return sess


class VramMonitor:
    """This process's dedicated VRAM from the WDDM per-process counter (NVML does not work on this machine), sampled in a thread."""

    def __init__(self, interval=3.0):
        self.interval, self.current_gb, self.peak_gb, self.attempts = interval, float("nan"), 0.0, 0
        self._stop, self._thread = threading.Event(), None

    @staticmethod
    def read_gb():
        ps = (f"(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}_*)\\Dedicated Usage').CounterSamples"  # pid_1049_* must not match pid 10492
              " | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum")
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
            return float(out) / 1e9
        except (ValueError, subprocess.TimeoutExpired, OSError):
            return float("nan")

    def sample(self):
        self.attempts += 1
        gb = self.read_gb()
        if gb == gb:
            self.current_gb, self.peak_gb = gb, max(self.peak_gb, gb)
        return gb

    def start(self):
        if self._thread is None:
            def loop():
                while not self._stop.is_set():
                    self.sample()
                    self._stop.wait(self.interval)
            self._thread = threading.Thread(target=loop, name="vram", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    @staticmethod
    def device_gb():
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 1e9, total / 1e9  # all processes together


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    linear: torch.Tensor     # [3, H, W] denoised linear radiance (CUDA)
    log: torch.Tensor        # [3, H, W] network output, log-irradiance
    mask: torch.Tensor       # [1, H, W] disocclusion mask that was fed in (all 0 without history)
    timings: dict            # milliseconds: upload, demod, warp_mask, pack, denoise (ORT kernels), remod, total
    frame_index: int
    history_used: bool
    history_reset: str | None  # why the history was not used: "start" | "discontinuity" | "spatial-only" | None
    inputs: Frame | None = None  # the frame's INPUT_FIELDS on the device, as the engine used them (the viewer reuses them for display)


@dataclass
class _Prev:
    out: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    index: int
    seq: str


def _now():
    torch.cuda.synchronize()
    return time.perf_counter()


def mirror_tile(x, h, w):
    """[B, C, fh, fw] -> [B, C, h, w] (h >= fh, w >= fw) by mirrored tiling."""
    fh, fw = x.shape[-2:]
    rows = []
    for iy in range(-(-h // fh)):
        row = torch.cat([x.flip(-1) if ix % 2 else x for ix in range(-(-w // fw))], dim=-1)
        rows.append(row.flip(-2) if iy % 2 else row)
    return torch.cat(rows, dim=-2)[..., :h, :w].contiguous()


class DenoiserEngine:
    def __init__(self, onnx_path=None, *, eps=None, nhwc=True, device="cuda", temporal=True, monitor_vram=False):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch")
        self.path = Path(onnx_path) if onnx_path else DEFAULT_ONNX
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found: run  RT\\Scripts\\python.exe src\\export_onnx.py --only 512")
        self.device = torch.device(device)
        self.eps = float(eps if eps is not None else yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]["epsilon"])
        self.session = make_session(self.path, nhwc=nhwc)
        inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        if inp.name != IN_NAME or out.name != OUT_NAME or list(inp.shape[:2]) != [1, 14]:
            raise ValueError(f"{self.path.name} is not a LuminaRT graph ({inp.name} {inp.shape} -> {out.name} {out.shape})")
        self.h, self.w = int(inp.shape[2]), int(inp.shape[3])
        self._x = torch.zeros(1, 14, self.h, self.w, dtype=TORCH_DT[inp.type], device=self.device)  # persistent device buffers,
        self._y = torch.zeros(1, 3, self.h, self.w, dtype=TORCH_DT[out.type], device=self.device)   # bound once
        self._io = self.session.io_binding()
        self._io.bind_input(inp.name, "cuda", 0, NP_DT[inp.type], tuple(self._x.shape), self._x.data_ptr())
        self._io.bind_output(out.name, "cuda", 0, NP_DT[out.type], tuple(self._y.shape), self._y.data_ptr())
        self.temporal, self._prev = temporal, None
        self.vram = VramMonitor()
        torch.cuda.synchronize()
        self._run()  # warm-up of the ORT graph: cuDNN heuristics / kernel loading happen here, not on the first real frame
        self._warm_up_pipeline()
        if monitor_vram:
            self.vram.sample()
            self.vram.start()

    def _warm_up_pipeline(self):
        """Two synthetic frames through the whole pipeline (demod, warp, mask, pack, remod) so PyTorch's kernels are loaded too."""
        h, w = self.h, self.w
        g = torch.Generator().manual_seed(0)
        frame = Frame(noisy=torch.rand(3, h, w, generator=g), albedo=torch.rand(3, h, w, generator=g) * 0.8 + 0.1,
                      normal=torch.nn.functional.normalize(torch.randn(3, h, w, generator=g), dim=0), depth=torch.rand(1, h, w, generator=g),
                      flow=torch.randn(2, h, w, generator=g) * 2, index=0, seq="warm-up")
        self.denoise(frame)
        self.denoise(replace(frame, index=1))
        self.reset_history()

    @property
    def providers(self):
        return self.session.get_providers()

    @property
    def graph_size(self):
        return self.h, self.w

    @property
    def precision(self):
        """'FP16' or 'FP32': the type of the graph's input / output tensors."""
        return "FP16" if self._x.dtype == torch.float16 else "FP32"

    def _run(self):
        torch.cuda.synchronize()  # everything PyTorch queued (the features) must be finished before ORT's stream reads it
        self.session.run_with_iobinding(self._io)
        torch.cuda.synchronize()  # ... and ORT's output must be finished before PyTorch's stream reads it

    def reset_history(self):
        """Forget the previous output: the next frame is denoised like frame 0 (history = its own noisy input, mask 0)."""
        self._prev = None

    def set_temporal(self, on):
        """Full temporal (True) or Spatial-Only (False). Changing the mode also resets the history."""
        if bool(on) != self.temporal:
            self.temporal = bool(on)
            self.reset_history()

    @torch.no_grad()
    def denoise(self, frame):
        times = [_now()]
        f = frame.to(self.device, inputs_only=True)
        fh, fw = f.noisy.shape[-2:]
        if (fh > self.h) or (fw > self.w):
            raise ValueError(f"frame {fw}x{fh} is larger than the {self.w}x{self.h} graph {self.path.name}")
        times.append(_now())
        noisy, guard = log_demod(f.noisy[None], f.albedo[None], self.eps)                       # 1. demodulation
        times.append(_now())
        prev, reason = self._prev, None                                                          # 2. history + mask
        if prev is not None and (prev.seq != f.seq or prev.index + 1 != f.index):
            prev, reason = None, "discontinuity"      # a seek / skipped frame: the flow would not match the stored history
        if prev is None and reason is None:
            reason = "start"
        use_history = self.temporal and prev is not None
        if use_history:
            history, mask = reproject(prev.out, f.depth[None], f.normal[None], prev.depth, prev.normal, f.flow[None])
            reason = None
        else:
            history, mask = noisy, torch.zeros_like(f.depth[None])
            reason = reason if self.temporal else "spatial-only"
        times.append(_now())
        x = torch.cat([noisy, history, mask, f.normal[None], f.depth[None], f.albedo[None]], dim=1)   # 3. pack (train.model_input)
        if (fh, fw) != (self.h, self.w):
            x = mirror_tile(x, self.h, self.w)
        self._x.copy_(x)
        times.append(_now())
        self._run()                                                                              # 4. ONNX Runtime
        times.append(_now())
        out = self._y[..., :fh, :fw].to(torch.float32, copy=True)  # a COPY even for fp32-I/O graphs: the next run overwrites self._y
        linear = remodulate(out, f.albedo[None], guard, self.eps)                                # 5. remodulation
        times.append(_now())
        if self.temporal:
            self._prev = _Prev(out=out, depth=f.depth[None], normal=f.normal[None], index=f.index, seq=f.seq)
        ms = {k: (times[i + 1] - times[i]) * 1e3 for i, k in enumerate(STAGES)}
        ms["total"] = (times[-1] - times[0]) * 1e3
        return Result(linear=linear[0], log=out[0], mask=mask[0], timings=ms, frame_index=f.index, history_used=use_history, history_reset=reason,
                      inputs=f)

    def vram_snapshot(self):
        """{'process_gb', 'peak_process_gb', 'device_used_gb', 'device_total_gb'} (process figures from the VramMonitor, sampled if none yet)."""
        if self.vram.attempts == 0:  # one blocking sample if the background monitor never ran (never on every call: PowerShell takes ~1.5 s)
            self.vram.sample()
        used, total = self.vram.device_gb()
        return {"process_gb": self.vram.current_gb, "peak_process_gb": self.vram.peak_gb, "device_used_gb": used, "device_total_gb": total}


# --------------------------------------------------------------------------- #
# evaluation (the headless smoke test)
# --------------------------------------------------------------------------- #
def evaluate(engine, seq_dirs, *, log=print):
    """Run real sequences through the engine (both noise seeds, Full temporal and Spatial-Only) and score them like train.validate:
    ACES + sRGB display with the exposure of the 512-SPP reference, PSNR / SSIM against that reference."""
    import train as T  # the very same display transform and metrics as training
    rec = {"noisy": [], "spatial": [], "full": []}
    timings, nonfinite = [], 0
    for seq_dir in seq_dirs:
        t0 = time.perf_counter()
        seq = Sequence(seq_dir, with_ref=True, with_b=True).load_all()
        for seed in ("A", "B"):
            for mode in ("full", "spatial"):
                engine.set_temporal(mode == "full")
                engine.reset_history()
                for t in range(seq.n):
                    fr = seq.frame(t, seed)
                    res = engine.denoise(fr)
                    nonfinite += int((~torch.isfinite(res.linear)).sum()) + int((~torch.isfinite(res.log)).sum())
                    ref = fr.ref.to(engine.device)[None]
                    expo = T.exposure_from_reference(ref)
                    ref_d = T.display(ref, expo)
                    shown = {mode: res.linear[None]}
                    if mode == "full":
                        shown["noisy"] = fr.noisy.to(engine.device)[None]
                        timings.append(res.timings)
                    for name, lin in shown.items():
                        d = T.display(lin, expo)
                        rec[name].append({"psnr": float(T.psnr(d, ref_d)[0]), "ssim": float(T.ssim(d, ref_d)[0]), "frame": t, "seq": seq.name, "seed": seed})
        log(f"  {seq.name}: {time.perf_counter() - t0:.1f} s", flush=True)
    engine.set_temporal(True)
    engine.reset_history()
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    out = {"nonfinite": nonfinite, "timings": timings}
    for name, rows in rec.items():
        f0, f7 = [r for r in rows if r["frame"] == 0], [r for r in rows if r["frame"] == seq.n - 1]
        out[name] = {"psnr": mean(rows, "psnr"), "ssim": mean(rows, "ssim"), "f0": (mean(f0, "psnr"), mean(f0, "ssim")),
                     "f7": (mean(f7, "psnr"), mean(f7, "ssim")), "rows": rows}
    return out


def summarize_timings(timings):
    keys = list(STAGES) + ["total"]
    return {k: {"mean": float(np.mean([t[k] for t in timings])), "median": float(np.median([t[k] for t in timings])),
                "p95": float(np.percentile([t[k] for t in timings], 95))} for k in keys}


def main():
    ap = argparse.ArgumentParser(description="LuminaRT denoiser engine: headless smoke test on real validation sequences.")
    ap.add_argument("--smoke", action="store_true", help="run the engine on validation sequences and score it like train.validate")
    ap.add_argument("--onnx", default=None, help=f"graph to load (default {DEFAULT_ONNX.relative_to(ROOT)})")
    ap.add_argument("--sequences", default="seq_0019", help="a sequence name, a comma list, or 'all'")
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args()
    if not args.smoke:
        ap.error("nothing to do: pass --smoke (the viewer is runtime/viewer.py)")
    available = list_sequences(args.dataset_dir, "val")
    wanted = available if args.sequences == "all" else [d for d in available if d.name in {s.strip() for s in args.sequences.split(",")}]
    if not wanted:
        sys.exit(f"no such validation sequence(s) {args.sequences!r}; found {[d.name for d in available][:3]}...")
    engine = DenoiserEngine(args.onnx, monitor_vram=True)
    print(f"engine: {engine.path.name} {engine.w}x{engine.h} | providers {engine.providers} | torch {torch.__version__}", flush=True)
    res = evaluate(engine, wanted)
    print(f"\nscored {len(wanted)} validation sequence(s), both seeds, Full temporal + Spatial-Only; NaN/Inf values: {res['nonfinite']}")
    print(f"  {'':14s}{'all frames':>18s}{'frame 0':>18s}{'frame 7':>18s}")
    for name in ("noisy", "spatial", "full"):
        r = res[name]
        print(f"  {name:14s}{r['psnr']:11.2f} /{r['ssim']:6.3f}{r['f0'][0]:11.2f} /{r['f0'][1]:6.3f}{r['f7'][0]:11.2f} /{r['f7'][1]:6.3f}")
    ckpt = ROOT / "checkpoints" / "best_v2.pt"
    if args.sequences == "all" and ckpt.exists():
        stored = torch.load(ckpt, map_location="cpu", weights_only=True)["val"]["variants"]
        for name in ("full", "spatial"):
            s, r = stored[name], res[name]
            print(f"  best_v2.pt stored {name}: {s['psnr']:.2f} dB / {s['ssim']:.3f}  ->  engine {r['psnr']:.2f} / {r['ssim']:.3f}  "
                  f"(delta {r['psnr'] - s['psnr']:+.3f} dB, {r['ssim'] - s['ssim']:+.4f})")
    seq19 = [r for r in res["full"]["rows"] if r["seq"] == "seq_0019" and r["frame"] == 7 and r["seed"] == "A"]
    if seq19:
        print(f"  seq_0019 frame 7 (seed A, full): {seq19[0]['psnr']:.2f} dB")
    s = summarize_timings(res["timings"])
    print("  per-frame timings (ms, mean / median / p95): " + "  ".join(f"{k} {s[k]['mean']:.2f}/{s[k]['median']:.2f}/{s[k]['p95']:.2f}" for k in ("denoise", "total")))
    print("  stages (mean ms): " + ", ".join(f"{k} {s[k]['mean']:.2f}" for k in STAGES))
    snap = engine.vram_snapshot()
    print(f"  VRAM: process {snap['process_gb']:.2f} GB (peak {snap['peak_process_gb']:.2f}), device in use {snap['device_used_gb']:.2f} of {snap['device_total_gb']:.2f} GB")
    sys.exit(0 if res["nonfinite"] == 0 else 1)


if __name__ == "__main__":
    main()
