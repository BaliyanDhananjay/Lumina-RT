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
  5. stability guard     (v3.0.1) the output is made finite and limited to a ceiling, see "Stability guard" below
  6. remodulation        linear radiance = expm1(out) * (A_safe + eps)                                             dataset.remodulate

Stability guard (v3.0.1). The network feeds its own output back as the next frame's history. That loop has a gain of about 1 and the network adds
a small POSITIVE correction at bright pixels every frame, so a bright, persistent feature grows without bound. Measured on v3.0.0: on a moving-camera
shot an HDR highlight (radiance ~250 .. 2,500) reached 1e4 after ~155 frames and overflowed float32 at frame 219; with a locked-off camera (zero motion,
so nothing blurs the history) a noise-free emitter of radiance 100 diverged within ~30 frames and a plain grey wall within ~300. Every frame's network
output now goes through two limits before it is remodulated, written or stored as the next history:
  * a CEILING (frames that use the history): a pixel's output may not exceed the brightest sample of THIS frame's own 1-SPP input, in demodulated
    irradiance and per channel, within the CEILING_WINDOW x CEILING_WINDOW window around it, unless it is at or below CEILING_FLOOR in radiance (the level
    the loss clamps its targets at, i.e. what the network was trained to output): such pixels are never touched. A denoised value cannot be brighter than the samples
    it is made from, so a noise-free emitter keeps its radiance whatever it is, and a bright feature can no longer grow;
  * non-finite values (NaN / +-Inf) are replaced by the frame's own noisy value (finite, and not above the ceiling), and the history is dropped after
    that frame ("nonfinite_reset"). A placeholder such as 1e30 is never substituted.
Result.guard says what was done (GuardStats). A frame with more than RUNAWAY_FRAME_FRACTION of its pixels more than RUNAWAY_RATIO x above their ceiling
drops the history too ("runaway_reset"). A frame without history (the first of a shot, the one after a reset, every frame of the spatial-only mode)
has no recurrence behind it: it only gets the non-finite replacement and is bit-identical to v3.0.0, so "a frame without history equals the spatial-only
result" still holds. DenoiserEngine(stability_guard=False) is the unguarded v3.0.0 engine, for measurements and for the tests that must show the loop diverging.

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
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch  # MUST come before onnxruntime: on Windows ORT then binds to torch's CUDA 12 / cuDNN 9 DLLs
import torch.nn.functional as F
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
STAGES = ("upload", "demod", "warp_mask", "pack", "denoise", "guard", "remod")
INPUT_FIELDS = ("noisy", "albedo", "normal", "depth", "flow")  # what the denoiser reads; ref / noisy_b are for evaluation only

# Stability guard (see the module docstring); the values were measured on the 20 validation scenes, a 240-frame unseen shot and synthetic static scenes
CEILING_WINDOW = 9             # the ceiling is the maximum of the frame's own demodulated irradiance over a 9 x 9 pixel window (per channel) ...
CEILING_FLOOR = 100.0          # ... but never below this radiance: configs/default.yaml's loss target clamp, the level the network was trained to output
RUNAWAY_RATIO = 16.0           # an output more than this many times above its ceiling is a runaway (the 20 validation scenes never come close: at most 8x)
RUNAWAY_FRAME_FRACTION = 0.05  # a frame with more than this fraction of its pixels in runaway drops the recurrent history (runaway pixels are limited either way)
NO_CEILING = 88.0              # log-irradiance used where a ceiling or a fallback is not finite: 88.7 is where expm1 overflows float32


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
# stability guard
# --------------------------------------------------------------------------- #
class GuardStats:
    """What the stability guard did to one frame's output. The pixel counts of the ceiling are computed when they are first read (a few small
    kernels that the viewer, which never reads them, does not pay for); everything else is known when the frame is done."""

    def __init__(self, nonfinite_pixels=0, nonfinite_values=0, history_dropped=None, excess=None):
        self.nonfinite_pixels = nonfinite_pixels    # pixels whose network output held a NaN / Inf: replaced by the frame's own (clamped) noisy value
        self.nonfinite_values = nonfinite_values    # ... and the number of such values (3 per pixel at most)
        self.history_dropped = history_dropped      # "nonfinite_reset" | "runaway_reset": why the recurrent history was dropped AFTER this frame
        self._excess, self._limited, self._runaway = excess, None, None   # excess = network output - ceiling [1, 3, H, W] (None: no ceiling)

    @property
    def limited_pixels(self):
        """Pixels whose output was above the ceiling and was limited to it (0 on a frame without history: it has no ceiling)."""
        if self._limited is None:
            self._limited = 0 if self._excess is None else int((self._excess > 0).any(1).sum())
        return self._limited

    @property
    def runaway_pixels(self):
        """... of which this many were more than RUNAWAY_RATIO x above it (in 1 + irradiance, i.e. more than log(RUNAWAY_RATIO) above it in the log domain)."""
        if self._runaway is None:
            self._runaway = 0 if self._excess is None else int((self._excess > math.log(RUNAWAY_RATIO)).any(1).sum())
        return self._runaway

    def as_dict(self):
        return {"nonfinite_pixels": self.nonfinite_pixels, "nonfinite_values": self.nonfinite_values, "limited_pixels": self.limited_pixels,
                "runaway_pixels": self.runaway_pixels, "history_dropped": self.history_dropped}

    def __repr__(self):
        return f"GuardStats({self.as_dict()})"


def stability_ceiling(noisy_log, den, *, window=CEILING_WINDOW, floor=CEILING_FLOOR):
    """Per-pixel ceiling of the network's log-irradiance output, [B, 3, H, W].

    noisy_log: the frame's log1p(demodulated irradiance) as the network sees it; den: A_safe + eps of the demodulation (the factor that remodulation
    multiplies back). The ceiling is the maximum of noisy_log over a window x window box per channel (the logarithm is monotone, so this is the log of
    the brightest sample around the pixel; two 1-D passes), and never below log1p(floor / den), i.e. never below `floor` in radiance.
    """
    pad = window // 2
    peak = F.max_pool2d(F.max_pool2d(noisy_log, (1, window), 1, (0, pad)), (window, 1), 1, (pad, 0))
    if not torch.is_tensor(floor):
        floor = torch.tensor(floor, dtype=den.dtype, device=den.device)
    return torch.maximum(peak, torch.log1p(torch.div(floor, den)))


def repair_output(out, noisy_log, ceiling=None):
    """The non-finite replacement: every value of `out` that is NaN / +-Inf becomes the frame's own noisy value (clamped to the ceiling when there is
    one, and always finite). -> (out, bad pixels, bad values). A ceiling that is itself not finite (a corrupt input pixel) is taken as 'no ceiling'."""
    bad = ~torch.isfinite(out)
    fallback = torch.nan_to_num(noisy_log, nan=0.0, posinf=NO_CEILING, neginf=0.0).clamp(max=NO_CEILING)
    if ceiling is not None:
        fallback = torch.minimum(fallback, ceiling)
    return torch.where(bad, fallback, out), int(bad.any(1).sum()), int(bad.sum())


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    linear: torch.Tensor     # [3, H, W] denoised linear radiance (CUDA)
    log: torch.Tensor        # [3, H, W] network output, log-irradiance (after the stability guard)
    mask: torch.Tensor       # [1, H, W] disocclusion mask that was fed in (all 0 without history)
    timings: dict            # milliseconds: upload, demod, warp_mask, pack, denoise (ORT kernels), guard, remod, total
    frame_index: int
    history_used: bool
    history_reset: str | None  # why the history was not used: "start" | "discontinuity" | "spatial-only" | "nonfinite_reset" | "runaway_reset" | None
    inputs: Frame | None = None  # the frame's INPUT_FIELDS on the device, as the engine used them (the viewer reuses them for display)
    guard: GuardStats | None = None  # what the stability guard did to this frame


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
    def __init__(self, onnx_path=None, *, eps=None, nhwc=True, device="cuda", temporal=True, monitor_vram=False, stability_guard=True):
        """stability_guard=False restores the v3.0.0 behaviour (no ceiling, no non-finite replacement); it exists to measure what the guard does and
        for the tests that must show the unguarded loop diverging. Never switch it off for real work."""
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
        self.stability_guard, self._dropped = bool(stability_guard), None   # _dropped: why the guard dropped the history after the last frame
        self._floor = torch.tensor(CEILING_FLOOR, dtype=torch.float32, device=self.device)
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
        self._prev, self._dropped = None, None

    def set_temporal(self, on):
        """Full temporal (True) or Spatial-Only (False). Changing the mode also resets the history."""
        if bool(on) != self.temporal:
            self.temporal = bool(on)
            self.reset_history()

    @torch.no_grad()
    def _limit(self, out, noisy, den, recurrent):
        """Stage 5, the stability guard (module docstring): out [1, 3, H, W] network output (log-irradiance), noisy = this frame's log1p(irradiance),
        den = A_safe + eps, recurrent = whether this frame used the history (only then is there a ceiling). -> (guarded output, GuardStats). The common
        frame costs a handful of kernels and two scalar reads; the work for non-finite values and for runaway counting happens only when a frame needs it."""
        h, w = out.shape[-2:]
        ceiling = stability_ceiling(noisy, den, floor=self._floor) if recurrent else None
        probe = out - ceiling if ceiling is not None else out       # finite everywhere unless the network output (or a corrupt input pixel) is not
        lo, hi = (float(v) for v in torch.aminmax(probe))
        bad_pixels = bad_values = 0
        if not (math.isfinite(lo) and math.isfinite(hi)):           # rare: NaN / Inf from the network
            if ceiling is not None:
                ceiling = torch.nan_to_num(ceiling, nan=NO_CEILING, posinf=NO_CEILING, neginf=NO_CEILING)
            out, bad_pixels, bad_values = repair_output(out, noisy, ceiling)
            probe = out - ceiling if ceiling is not None else out
            hi = float(probe.amax())
        if ceiling is not None:
            out = torch.minimum(out, ceiling)
        dropped = None
        if bad_pixels:
            dropped = "nonfinite_reset"                             # the state is poisoned: the next frame starts over
        elif ceiling is not None and hi > math.log(RUNAWAY_RATIO):  # rare: one pixel is far above its ceiling; is it a region?
            if int((probe > math.log(RUNAWAY_RATIO)).any(1).sum()) > RUNAWAY_FRAME_FRACTION * h * w:
                dropped = "runaway_reset"
        return out, GuardStats(bad_pixels, bad_values, dropped, probe if ceiling is not None else None)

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
            reason = self._dropped or "start"         # the guard dropped the history after the previous frame, or this is the first frame
        self._dropped = None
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
        if self.stability_guard:                                                                 # 5. stability guard
            den = torch.where(guard > 0.5, 1.0, f.albedo[None]) + self.eps                       # A_safe + eps, the factor remodulation multiplies back
            out, stats = self._limit(out, noisy, den, use_history)
            times.append(_now())
            linear = torch.expm1(out) * den                                                      # 6. remodulation (dataset.remodulate, sharing `den`)
        else:                                                                                    # the unguarded v3.0.0 pipeline
            stats = GuardStats()
            times.append(_now())
            linear = remodulate(out, f.albedo[None], guard, self.eps)
        times.append(_now())
        if stats.history_dropped:
            self._prev, self._dropped = None, stats.history_dropped
        elif self.temporal:
            self._prev = _Prev(out=out, depth=f.depth[None], normal=f.normal[None], index=f.index, seq=f.seq)
        ms = {k: (times[i + 1] - times[i]) * 1e3 for i, k in enumerate(STAGES)}
        ms["total"] = (times[-1] - times[0]) * 1e3
        return Result(linear=linear[0], log=out[0], mask=mask[0], timings=ms, frame_index=f.index, history_used=use_history, history_reset=reason,
                      inputs=f, guard=stats)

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
    guard = {"nonfinite_pixels": 0, "limited_pixels": 0, "runaway_pixels": 0, "frames_limited": 0, "frames": 0, "max_limited_in_a_frame": 0, "history_drops": 0}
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
                    if mode == "full" and res.guard is not None:
                        g = res.guard
                        guard["frames"] += 1
                        guard["nonfinite_pixels"] += g.nonfinite_pixels
                        guard["limited_pixels"] += g.limited_pixels
                        guard["runaway_pixels"] += g.runaway_pixels
                        guard["frames_limited"] += g.limited_pixels > 0
                        guard["max_limited_in_a_frame"] = max(guard["max_limited_in_a_frame"], g.limited_pixels)
                        guard["history_drops"] += g.history_dropped is not None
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
    out = {"nonfinite": nonfinite, "timings": timings, "guard": guard}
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
    g = res["guard"]
    print(f"  stability guard (Full temporal, {g['frames']} frames): {g['limited_pixels']} pixel(s) limited to the ceiling in {g['frames_limited']} frame(s) "
          f"(at most {g['max_limited_in_a_frame']} in one), runaway {g['runaway_pixels']}, non-finite {g['nonfinite_pixels']}, history drops {g['history_drops']}")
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
