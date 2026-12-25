"""LuminaRT Phase 4: export the trained denoiser to static FP16 ONNX graphs, verify them against PyTorch, benchmark ONNX Runtime.

Graph contract (what runtime/denoiser_engine.py feeds in Phase 5): one graph per resolution, static shapes, opset 17
    input   "features"      float16 [1, 14, H, W]  the 14 network channels of blueprint stage 5:
                            0:3 noisy log-demodulated radiance, 3:6 history (previous output warped by the motion vectors),
                            6 disocclusion mask, 7:10 view-space normal (+X right, +Y down, +Z towards the camera),
                            10 normalised depth clamp(Z, 0, 30) / 30, 11:14 albedo
    output  "denoised_log"  float16 [1, 3, H, W]   log-irradiance; linear radiance C = expm1(out) * (A_safe + 1e-3), where
                            A_safe = 1 for albedo < 1e-2 (dataset.remodulate)
Demodulation, motion warp, disocclusion mask and remodulation stay OUTSIDE the graph (separate Phase 5 profiler stages). H and
W are reflect-padded to a multiple of 16 INSIDE the graph and cropped back (1080 -> 1088 -> 1080), so callers pass native sizes.
The same facts are stored in each file's metadata_props.

Pipeline (every step prints what it found):
  1. FP32 export (torch.onnx, opset 17, static shape) -> FP16 conversion (onnxruntime.transformers.float16) -> topological
     sort of the converted graph (the converter emits the Cast for Resize's fp32 `scales` after its consumer) -> onnx.checker.
  2. Parity at every target resolution on real validation features (mirror-tiled to 1280x720 / 1920x1080): PyTorch FP32
     (TF32 off) vs ORT CUDAExecutionProvider FP32 and FP16.
  3. End-to-end parity on the real validation set (the same train.validate used for training): PSNR / SSIM of best_v2.pt in
     PyTorch vs the ONNX graphs, plus the exact seq_0019 frame 7 PSNR.
  4. Latency: warm-up + timed runs with IOBinding on device-resident buffers (GPU path) and with host numpy in / out (end to
     end, includes both PCIe copies), mean / median / p95 / p99, FPS, process VRAM, achieved TFLOP/s.

Windows CUDA DLL order: `import torch` comes before onnxruntime (this module imports onnxruntime lazily), and every session
asserts that CUDAExecutionProvider is really active instead of silently running on the CPU. onnxruntime-gpu stays at 1.26.0.

Usage (project root):
    RT\\Scripts\\python.exe src\\export_onnx.py                   # all four steps for 720p, 1080p and the 512x512 viewer size
    RT\\Scripts\\python.exe src\\export_onnx.py --only 512        # just checkpoints\\luminart_512_{fp32,fp16}.onnx; 720p / 1080p files untouched
    RT\\Scripts\\python.exe src\\export_onnx.py --sweep           # + provider-option comparison at the first size
    RT\\Scripts\\python.exe src\\export_onnx.py --skip-validation --skip-bench      # export + resolution parity only
    RT\\Scripts\\python.exe tests\\test_phase4.py                  # unit / smoke tests
"""
import argparse
import copy
import gc
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch  # MUST come before onnxruntime: on Windows ORT then binds to torch's CUDA 12 / cuDNN 9 DLLs
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
import train as T  # noqa: E402
from dataset import LuminaDataset, remodulate  # noqa: E402
from losses import LuminaLoss  # noqa: E402
from model import LuminaRTNet  # noqa: E402
from warping import warp  # noqa: E402

IN_NAME, OUT_NAME, OPSET = "features", "denoised_log", 17
TARGETS_MS = {720: 4.5, 1080: 8.0}  # blueprint Phase 4: single-frame inference latency per target height
VIEWER_SIZE = (512, 512)            # the validation / viewer frame size: luminart_512_{fp32,fp16}.onnx (no blueprint latency target)
DEFAULT_CKPT = "checkpoints/best_v2.pt"  # the shipped model; any other checkpoint must be exported with --out-dir
TORCH_DT = {"tensor(float16)": torch.float16, "tensor(float)": torch.float32}
NP_DT = {"tensor(float16)": np.float16, "tensor(float)": np.float32}


# --------------------------------------------------------------------------- #
# graph export
# --------------------------------------------------------------------------- #
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def tagged(path, tag):
    """checkpoints/luminart_fp16.onnx + '720p' -> checkpoints/luminart_720p_fp16.onnx"""
    path = Path(path)
    return path.with_name(path.name.replace("luminart_", f"luminart_{tag}_", 1))


def contract_meta(state, ckpt, eps):
    full = state["val"]["variants"]["full"]
    return {
        "luminart.input": f"{IN_NAME} [1,14,H,W]: 0:3 noisy log1p(C/(A_safe+eps)); 3:6 history = previous output warped by the motion "
                          "vectors; 6 disocclusion mask; 7:10 view-space normal (+X right, +Y down, +Z to camera); "
                          "10 depth clamp(Z,0,30)/30; 11:14 albedo",
        "luminart.output": f"{OUT_NAME} [1,3,H,W]: log-irradiance; C = expm1(out) * (A_safe + eps), A_safe = 1 where albedo < 0.01",
        "luminart.epsilon": str(eps),
        "luminart.padding": "H and W are reflect-padded to a multiple of 16 inside the graph and cropped back",
        "luminart.opset": str(OPSET),
        "luminart.checkpoint": f"{Path(ckpt).name} epoch {state['epoch']} sha256:{sha256(ckpt)[:12]}",
        "luminart.val_full_psnr_ssim": f"{full['psnr']:.2f} dB / {full['ssim']:.3f}",
    }


def stamp(proto, meta):
    del proto.metadata_props[:]
    for k, v in meta.items():
        prop = proto.metadata_props.add()
        prop.key, prop.value = k, str(v)


def topo_sort(graph):
    """Reorder graph.node topologically (ORT's FP16 converter appends the Cast of Resize's `scales` after the Resize)."""
    produced = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    ordered, rest = [], list(graph.node)
    while rest:
        ready = [n for n in rest if all(i == "" or i in produced for i in n.input)]
        if not ready:
            raise RuntimeError("graph has a cycle or a dangling input")
        for n in ready:
            produced.update(n.output)
        ordered += ready
        rest = [n for n in rest if n not in ready]
    del graph.node[:]
    graph.node.extend(ordered)


def describe_graph(proto):
    import onnx
    ops = Counter(n.op_type for n in proto.graph.node)
    dtypes = Counter(onnx.TensorProto.DataType.Name(i.data_type) for i in proto.graph.initializer)
    io = [(i.name, onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type), [d.dim_value for d in i.type.tensor_type.shape.dim])
          for i in list(proto.graph.input) + list(proto.graph.output)]
    return ops, dtypes, io


def describe_casts(proto):
    """What the Cast nodes of a converted graph do: '4 Resize scales, 1 Pad amounts' ('other' would be a compute node left in FP32)."""
    uses = {}
    for n in proto.graph.node:
        for k, name in enumerate(n.input):
            uses.setdefault(name, []).append((n.op_type, k))
    graph_in, graph_out = {i.name for i in proto.graph.input}, {o.name for o in proto.graph.output}
    kinds = Counter()
    for n in proto.graph.node:
        if n.op_type != "Cast":
            continue
        consumers = uses.get(n.output[0], [])
        if n.input[0] in graph_in or n.output[0] in graph_out:
            kinds["I/O boundary"] += 1
        elif consumers and all(c == ("Resize", 2) for c in consumers):
            kinds["Resize scales"] += 1
        elif consumers and all(c == ("Pad", 1) for c in consumers):
            kinds["Pad amounts"] += 1
        else:
            kinds["other"] += 1
    return ", ".join(f"{v} {k}" for k, v in kinds.items()) or "none"


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LuminaRTNet.from_config(state["model_cfg"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def export_fp32(model, h, w, path, meta):
    """Static [1, 14, h, w] FP32 export, opset 17, constant-folded; metadata stamped; onnx.checker (full) clean."""
    import onnx
    net = StaticExport(copy.deepcopy(model).float().eval(), h, w)
    dummy = torch.randn(1, 14, h, w, device=next(net.parameters()).device)
    with warnings.catch_warnings(), torch.no_grad():  # no autograd: the trace would keep every activation (GBs at 1080p)
        warnings.simplefilter("ignore")  # TracerWarning: the core's pad branch is specialised to this (already padded) shape
        torch.onnx.export(net, (dummy,), str(path), opset_version=OPSET, input_names=[IN_NAME], output_names=[OUT_NAME],
                          do_constant_folding=True, dynamo=False)
    proto = onnx.load(str(path))
    proto = declare_static(proto, h, w)
    stamp(proto, {**meta, "luminart.precision": "fp32", "luminart.resolution": f"{w}x{h}"})
    assert_static(proto, h, w)
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, str(path))
    return proto


class StaticExport(nn.Module):
    """LuminaRTNet on a fixed h x w frame with the pad-to-16 / crop written with Python ints.

    LuminaRTNet.forward derives its padding from x.shape, which the tracer turns into runtime shape arithmetic
    (Shape / Mod / Concat / Reshape ...) and an undeclared output shape. Padding here, with the same reflect pad the model
    would apply, makes the exported graph a constant Pad -> core -> constant Slice with a static output [1, 3, h, w].
    model(pad(x))[..., :h, :w] == model(x) exactly: the blend base is pointwise and the core only sees the padded frame.
    """

    def __init__(self, model, h, w):
        super().__init__()
        self.model, self.h, self.w = model, h, w
        self.pad_h, self.pad_w = -h % model.divisor, -w % model.divisor
        self.mode = "reflect" if self.pad_h < h and self.pad_w < w else "replicate"

    def forward(self, x):
        if not (self.pad_h or self.pad_w):
            return self.model(x)
        x = F.pad(x, (0, self.pad_w, 0, self.pad_h), mode=self.mode)
        return self.model(x)[..., :self.h, :self.w]


def declare_static(proto, h, w):
    """ONNX shape inference, then declare the contract shapes the exporter left open (onnx.checker full_check verifies them)."""
    import onnx
    proto = onnx.shape_inference.infer_shapes(proto, data_prop=True)
    for tensor, shape in ((proto.graph.input[0], (1, 14, h, w)), (proto.graph.output[0], (1, 3, h, w))):
        dims = tensor.type.tensor_type.shape.dim
        if tuple(d.dim_value for d in dims) != shape:
            del dims[:]
            for size in shape:
                dims.add().dim_value = size
    return proto


def assert_static(proto, h, w):
    """Both tensors must declare fully static shapes (the Phase 5 engine allocates its buffers from them)."""
    for tensor, shape in ((proto.graph.input[0], (1, 14, h, w)), (proto.graph.output[0], (1, 3, h, w))):
        dims = tuple(d.dim_value for d in tensor.type.tensor_type.shape.dim)
        if dims != shape:
            raise RuntimeError(f"{tensor.name}: declared shape {dims}, expected the static {shape}")


def to_fp16(proto32, path, meta, keep_io_types=False):
    """FP32 graph -> FP16 graph. keep_io_types=False gives fp16 input / output (no boundary Casts, half the I/O bandwidth)."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    proto = convert_float_to_float16(copy.deepcopy(proto32), keep_io_types=keep_io_types)
    topo_sort(proto.graph)
    dims = [d.dim_value for d in proto32.graph.input[0].type.tensor_type.shape.dim]
    proto = declare_static(proto, dims[2], dims[3])
    stamp(proto, {**meta, "luminart.precision": "fp16" + (" (fp32 I/O)" if keep_io_types else ""), "luminart.resolution": f"{dims[3]}x{dims[2]}"})
    assert_static(proto, dims[2], dims[3])
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, str(path))
    return proto


# --------------------------------------------------------------------------- #
# onnxruntime sessions
# --------------------------------------------------------------------------- #
def require_cuda(sess):
    providers = sess.get_providers()
    if not providers or providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDAExecutionProvider is NOT active (session providers: {providers}): refusing to run on the CPU. "
                           "Check that torch is imported before onnxruntime and that onnxruntime-gpu is the pinned 1.26.0 (CUDA 12).")
    return providers


def make_session(path, *, nhwc=True, cuda_graph=False, tf32=False):
    import onnxruntime as ort
    ort.set_default_logger_severity(4)  # cudnn_frontend logs a benign "no execution plans" error per conv while it picks algorithms
    ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))  # no-op once torch is imported, kept for standalone use
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")  # a node without a CUDA kernel fails loudly here
    cuda = {"device_id": 0, "use_tf32": int(tf32), "cudnn_conv_algo_search": "EXHAUSTIVE", "prefer_nhwc": int(nhwc),
            "enable_cuda_graph": int(cuda_graph)}
    sess = ort.InferenceSession(str(path), options, providers=[("CUDAExecutionProvider", cuda)])
    require_cuda(sess)
    return sess


class Bound:
    """Persistent device buffers + IOBinding of one static session: what the Phase 5 engine does every frame."""

    def __init__(self, sess, h, w, device="cuda"):
        self.sess, self.h, self.w = sess, h, w
        inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
        if list(inp.shape) != [1, 14, h, w]:
            raise ValueError(f"graph input is {inp.shape}, expected [1, 14, {h}, {w}]")
        self.x = torch.zeros(1, 14, h, w, dtype=TORCH_DT[inp.type], device=device)
        self.y = torch.zeros(1, 3, h, w, dtype=TORCH_DT[out.type], device=device)
        self.io = sess.io_binding()
        self.io.bind_input(inp.name, "cuda", 0, NP_DT[inp.type], tuple(self.x.shape), self.x.data_ptr())
        self.io.bind_output(out.name, "cuda", 0, NP_DT[out.type], tuple(self.y.shape), self.y.data_ptr())

    def run(self):
        self.sess.run_with_iobinding(self.io)  # synchronous: ORT waits for its stream before returning

    def infer(self, x32):
        self.x.copy_(x32)
        torch.cuda.synchronize()  # the torch copy must be finished before ORT's stream reads the buffer
        self.run()
        return self.y.float().clone()


class OrtNet:
    """train.validate-compatible wrapper around a static 1-sample session (batches run sample by sample)."""

    def __init__(self, bound):
        self.bound = bound

    def eval(self):
        return self

    def __call__(self, x):
        return torch.cat([self.bound.infer(x[i:i + 1]) for i in range(x.shape[0])])


# --------------------------------------------------------------------------- #
# parity
# --------------------------------------------------------------------------- #
def mirror_tile(x, h, w):
    """[B, C, fh, fw] -> [B, C, h, w] (h >= fh, w >= fw) by mirrored tiling (keeps real statistics, no hard seams); the same
    as runtime/denoiser_engine.mirror_tile and numpy's pad(mode="symmetric")."""
    fh, fw = x.shape[-2:]
    rows = []
    for iy in range(-(-h // fh)):
        row = torch.cat([x.flip(-1) if ix % 2 else x for ix in range(-(-w // fw))], dim=-1)
        rows.append(row.flip(-2) if iy % 2 else row)
    return torch.cat(rows, dim=-2)[..., :h, :w].contiguous()


@torch.no_grad()
def real_features(model, cfg, seq=19, frame=7, device="cuda"):
    """The 14 network channels of a real validation frame, history = the model's own (warped) previous output."""
    ds = LuminaDataset("val", cfg=cfg["data"])
    s = ds.load(seq)
    batch = {k: s[k][None].to(device) for k in ("noisy_a", "noisy_b", "albedo", "guard", "normal", "depth", "flow")}
    masks = T.frame_masks(batch)
    _, preds = T.unroll(model, batch, None, 4, True, amp=False, keep=True, masks=masks)
    hist = warp(preds[frame - 1][:1], batch["flow"][:, frame])
    f = lambda k: batch[k][:, frame]
    x = T.model_input(f("noisy_a"), hist, masks[frame], f("normal"), f("depth"), f("albedo"))
    return {"x": x, "albedo": f("albedo"), "guard": f("guard"), "name": f"{ds.dirs[seq].name} frame {frame}"}


@torch.no_grad()
def parity(model, feats, h, w, graphs, eps, nhwc=True):
    """PyTorch FP32 (TF32 off) vs each ONNX graph on one real frame tiled to h x w -> {label: error stats}."""
    x, alb, guard = (mirror_tile(feats[k], h, w) for k in ("x", "albedo", "guard"))
    ref = model(x)
    lin_ref = remodulate(ref, alb, guard, eps)
    exposure = T.exposure_from_reference(lin_ref)
    ref_display = T.display(lin_ref, exposure)
    release()  # the full-size PyTorch reference pass leaves GBs cached: free them before ORT allocates its arenas
    out = {}
    for label, path in graphs.items():
        bound = Bound(make_session(path, nhwc=nhwc), h, w)
        y = bound.infer(x)
        err = (y - ref).abs()
        out[label] = {"max_abs": float(err.max()), "mean_abs": float(err.mean()), "max_rel": float((err / (ref.abs() + 1e-3)).max()),
                      "nonfinite": int((~torch.isfinite(y)).sum()),
                      "display_psnr": float(T.psnr(T.display(remodulate(y, alb, guard, eps), exposure), ref_display)[0]),
                      "ref_range": (float(ref.min()), float(ref.max()))}
        del bound, y, err
        release()
    return out


def release():
    """Give the GPU memory PyTorch's caching allocator holds back to the driver. Without this a 1080p FP32 reference leaves
    several GB cached, the next stage's ONNX Runtime arenas no longer fit next to it and WDDM starts paging VRAM (minutes per pass)."""
    gc.collect()
    torch.cuda.empty_cache()


def validation_parity(model, cfg, p32, p16, workers, nhwc=True):
    """best_v2.pt metrics on the real validation set: PyTorch (autocast / fp32) vs the 512x512 ONNX graphs, same code as training.

    One network alive at a time. The PyTorch rows run with the training defaults (TF32 on); the ONNX FP32 graph runs without TF32.
    """
    device = torch.device("cuda")
    ds = LuminaDataset("val", cfg=cfg["data"])
    crit = LuminaLoss.from_config(cfg["training"])
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    ort_net = lambda path: OrtNet(Bound(make_session(path, nhwc=nhwc), 512, 512))
    passes = (("pytorch autocast (training eval)", lambda: model, True), ("pytorch fp32", lambda: model, False),
              ("onnx fp32 (ORT CUDA, no TF32)", lambda: ort_net(p32), False), ("onnx fp16 (ORT CUDA)", lambda: ort_net(p16), False))
    results = {}
    try:
        for label, make, amp in passes:
            t0, net = time.perf_counter(), make()
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=workers, prefetch_factor=1 if workers else None)
            results[label] = T.validate(net, crit, loader, device, cfg["data"]["epsilon"], 4, amp, {19}, (0, 7))
            print(f"    {label}: {time.perf_counter() - t0:.0f} s", flush=True)
            del net, loader
            release()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved
    return results


# --------------------------------------------------------------------------- #
# benchmark
# --------------------------------------------------------------------------- #
def conv_gflops(model, h, w):
    """2 * MACs of every Conv2d for one h x w frame (h, w multiples of 16).

    Counted on a 64 x 64 frame and scaled by area, which is exact here (3x3 / pad 1 convs, 2x pooling), so no multi-GB
    full-resolution PyTorch forward is needed just to count operations.
    """
    total, hooks = [0], []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(lambda mod, i, o: total.__setitem__(
                0, total[0] + 2 * o.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1])))
    with torch.no_grad():
        model(torch.zeros(1, 14, 64, 64, device=next(model.parameters()).device))
    for hk in hooks:
        hk.remove()
    return total[0] / 1e9 * (h * w) / (64 * 64)


def process_vram_gb():
    """Dedicated GPU memory of THIS process (WDDM per-process counter; nvidia-smi / NVML do not work on this machine)."""
    ps = (f"(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}_*)\\Dedicated Usage').CounterSamples"  # pid_1049_* must not match pid 10492
          " | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum")
    try:
        return float(subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout.strip()) / 1e9
    except (ValueError, subprocess.TimeoutExpired):
        return float("nan")


def stats(ms):
    ms = np.asarray(ms)
    return {"mean": float(ms.mean()), "median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)),
            "p99": float(np.percentile(ms, 99)), "min": float(ms.min()), "max": float(ms.max()), "fps": 1000.0 / float(ms.mean())}


def bench_iobinding(path, h, w, x, warmup, iters, **opts):
    """GPU path: device-resident input / output bound once, run_with_iobinding timed (synchronous) -> list of ms."""
    b = Bound(make_session(path, **opts), h, w)
    b.x.copy_(x)
    torch.cuda.synchronize()
    for _ in range(warmup):
        b.run()
    torch.cuda.synchronize()
    ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        b.run()
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms, b


def bench_end_to_end(path, x, warmup, iters, **opts):
    """Host path: numpy in -> H2D -> kernels -> D2H -> numpy out, as a naive caller would run it -> list of ms."""
    sess = make_session(path, **opts)
    host = x.to(TORCH_DT[sess.get_inputs()[0].type]).cpu().numpy()
    for _ in range(warmup):
        sess.run([OUT_NAME], {IN_NAME: host})
    ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run([OUT_NAME], {IN_NAME: host})
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def print_validation(results):
    print(f"    {'':34s}{'full PSNR / SSIM':>20s}{'frame 0':>18s}{'frame 7':>18s}{'spatial-only':>18s}{'bias':>9s}{'flicker':>9s}   seq_0019 f7 (seed A)")
    for label, (metrics, rows) in results.items():
        v = metrics["variants"]
        f7 = next((r["psnr"][1] for r in rows if r["key"] == (19, 7)), float("nan"))
        full, sp = v["full"], v["spatial"]
        print(f"    {label:34s}{full['psnr']:11.2f} /{full['ssim']:6.3f}{full['psnr_frame'][0]:11.2f} /{full['ssim_frame'][0]:6.3f}"
              f"{full['psnr_frame'][7]:11.2f} /{full['ssim_frame'][7]:6.3f}{sp['psnr']:11.2f} /{sp['ssim']:6.3f}"
              f"{full['bias']:+9.4f}{full['flicker']:9.4f}   {f7:.2f} dB")


def print_latency(rows):
    print(f"    {'':26s}{'mean':>8s}{'median':>8s}{'p95':>8s}{'p99':>8s}{'min':>8s}{'max':>8s}{'FPS':>8s}   (ms)")
    for label, s in rows:
        print(f"    {label:26s}{s['mean']:8.2f}{s['median']:8.2f}{s['p95']:8.2f}{s['p99']:8.2f}{s['min']:8.2f}{s['max']:8.2f}{s['fps']:8.1f}")


def tag_for(h, w):
    """File-name tag of a static size: 720p / 1080p for the delivered resolutions, 512 for the square validation / viewer size."""
    return f"{h}p" if h != w else str(h)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Export best_v2.pt to static FP16 ONNX graphs, verify and benchmark them.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT, help=f"default {DEFAULT_CKPT}; any other checkpoint needs --out-dir")
    ap.add_argument("--out-dir", default=None, help="default: the directory of export.onnx_fp16_path (checkpoints/)")
    ap.add_argument("--only", default=None, metavar="TAGS",
                    help="comma list of sizes to export / verify / benchmark: 720p, 1080p, 512 (default: all three). "
                         "`--only 512` leaves the existing 720p / 1080p files untouched")
    ap.add_argument("--keep-io-fp32", action="store_true", help="fp32 input / output with Casts at the boundary instead of fp16 I/O")
    ap.add_argument("--no-nhwc", action="store_true", help="ORT default NCHW layout (prefer_nhwc is on by default: 36 -> 26.6 ms at 720p here)")
    ap.add_argument("--cuda-graph", action="store_true", help="enable_cuda_graph for the IOBinding benchmark")
    ap.add_argument("--sweep", action="store_true", help="also compare provider options / precisions at the first size")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers of the validation parity pass")
    return ap.parse_args(argv)


def select_sizes(cfg, only=None):
    """[(h, w)] to process: the config's target resolutions (listed as [W, H]) plus the 512 x 512 validation / viewer size."""
    known = {tag_for(h, w): (h, w) for w, h in cfg["export"]["target_resolutions"]}
    known[tag_for(*VIEWER_SIZE)] = VIEWER_SIZE
    if only is not None and not only.strip():
        raise SystemExit("--only needs at least one size: " + ", ".join(known))
    wanted = list(dict.fromkeys(t.strip() for t in only.split(","))) if only else list(known)  # de-duplicated, in the given order
    bad = [t for t in wanted if t not in known]
    if bad:
        raise SystemExit(f"unknown size(s) {bad}: choose from {list(known)}")
    return [known[t] for t in wanted]


def main():
    args = parse_args()
    cfg = yaml.safe_load(resolve(args.config).read_text())
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to PyTorch")
    import onnx
    import onnxruntime as ort
    device = torch.device("cuda")
    ckpt = resolve(args.checkpoint)
    default_out = resolve(cfg["export"]["onnx_fp16_path"]).parent
    if args.out_dir is None and (ckpt != resolve(DEFAULT_CKPT) or args.keep_io_fp32):
        sys.exit(f"--checkpoint {args.checkpoint} / --keep-io-fp32 would overwrite the shipped graphs in {default_out} (the tests, the engine and "
                 "the viewer use them): pass --out-dir DIR")
    model, state = load_model(ckpt, device)
    eps, nhwc = cfg["data"]["epsilon"], not args.no_nhwc
    full = state["val"]["variants"]["full"]
    print(f"torch {torch.__version__} | onnx {onnx.__version__} | onnxruntime {ort.__version__} | {torch.cuda.get_device_name()}", flush=True)
    print(f"checkpoint {ckpt.name}: epoch {state['epoch']}, {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"validation full {full['psnr']:.2f} dB / {full['ssim']:.3f}, sha256 {sha256(ckpt)[:16]}", flush=True)
    meta = contract_meta(state, ckpt, eps)
    out_dir = resolve(args.out_dir) if args.out_dir else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = select_sizes(cfg, args.only)

    print("\n== 1. export (opset 17, static shapes) ==", flush=True)
    graphs = {}
    for h, w in sizes:
        tag = tag_for(h, w)
        p32, p16 = (out_dir / tagged(cfg["export"][k], tag).name for k in ("onnx_fp32_path", "onnx_fp16_path"))
        t32, t16 = (p.with_name(p.stem + ".partial.onnx") for p in (p32, p16))  # an existing pair is replaced only once both new files check out
        try:
            proto32 = export_fp32(model, h, w, t32, meta)
            proto16 = to_fp16(proto32, t16, meta, keep_io_types=args.keep_io_fp32)
            for t in (t32, t16):
                onnx.checker.check_model(str(t), full_check=True)  # again from the file on disk, not from the in-memory proto
            os.replace(t32, p32)
            os.replace(t16, p16)
        finally:
            for t in (t32, t16):
                t.unlink(missing_ok=True)
        graphs[(h, w)] = (p32, p16)
        for p, proto in ((p32, proto32), (p16, proto16)):
            ops, dtypes, io = describe_graph(proto)
            print(f"  {p.name:28s} {p.stat().st_size / 1e6:6.2f} MB | initializers {dict(dtypes)} | io {io}", flush=True)
            print(f"  {'':28s} nodes {dict(ops)}", flush=True)
        print(f"  {w}x{h}: onnx.checker (full_check) clean for both graphs, also after reloading them from disk; the FP16 graph keeps no "
              f"compute node in FP32: its Cast nodes are {describe_casts(proto16)}", flush=True)

    if not args.skip_parity:
        print("\n== 2. numerical parity at the delivered resolutions (real validation frame, mirror-tiled; PyTorch FP32, TF32 off) ==", flush=True)
        release()
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        feats = real_features(model, cfg, device=device)
        print(f"  input: {feats['name']}, 14 channels from a 512x512 frame tiled up", flush=True)
        for (h, w), (p32, p16) in graphs.items():
            res = parity(model, feats, h, w, {"onnx fp32": p32, "onnx fp16": p16}, eps, nhwc)
            for label, r in res.items():
                print(f"  {w}x{h} {label:10s} max|err| {r['max_abs']:.3e}  mean|err| {r['mean_abs']:.3e}  max rel {r['max_rel']:.3e}  "
                      f"NaN/Inf {r['nonfinite']}  display PSNR vs PyTorch {r['display_psnr']:6.1f} dB  (output range {r['ref_range'][0]:.2f} .. {r['ref_range'][1]:.2f})", flush=True)

    release()
    if not args.skip_validation:
        print("\n== 3. end-to-end parity on the real validation set (20 sequences x 2 seeds x 8 frames, native 512x512) ==", flush=True)
        free, total = torch.cuda.mem_get_info()
        print(f"  (GPU memory free before this stage: {free / 1e9:.2f} of {total / 1e9:.2f} GB)", flush=True)
        if VIEWER_SIZE in graphs:  # the delivered checkpoints/luminart_512_*.onnx files themselves
            print(f"  graphs under test: {graphs[VIEWER_SIZE][0].name}, {graphs[VIEWER_SIZE][1].name}", flush=True)
            results = validation_parity(model, cfg, *graphs[VIEWER_SIZE], args.workers, nhwc)
        else:  # 512 not selected: parity of the same weights through temporary graphs
            print("  graphs under test: temporary 512x512 exports (the 512 size was not selected)", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                q32, q16 = Path(tmp) / "luminart_512_fp32.onnx", Path(tmp) / "luminart_512_fp16.onnx"
                proto32 = export_fp32(model, *VIEWER_SIZE, q32, meta)
                to_fp16(proto32, q16, meta, keep_io_types=args.keep_io_fp32)
                results = validation_parity(model, cfg, q32, q16, args.workers, nhwc)
        print_validation(results)
        print(f"  stored in {ckpt.name}: full {full['psnr']:.2f} dB / {full['ssim']:.3f}, frame 0 {full['psnr_frame'][0]:.2f} / {full['ssim_frame'][0]:.3f}, "
              f"frame 7 {full['psnr_frame'][7]:.2f} / {full['ssim_frame'][7]:.3f}", flush=True)

    if not args.skip_bench:
        release()
        print(f"\n== 4. latency: {args.warmup} warm-up + {args.iters} timed runs, CUDAExecutionProvider, "
              f"{'NHWC' if nhwc else 'NCHW'}{' + CUDA graph' if args.cuda_graph else ''}, {'fp32' if args.keep_io_fp32 else 'fp16'} I/O ==", flush=True)
        feats = real_features(model, cfg, device=device)
        summary = []
        for h, w in sizes:
            x = mirror_tile(feats["x"], h, w)
            gflops = conv_gflops(model, -(-h // 16) * 16, -(-w // 16) * 16)
            release()
            base = process_vram_gb()  # CUDA context + model + this frame, the PyTorch cache released
            ms_gpu, bound = bench_iobinding(graphs[(h, w)][1], h, w, x, args.warmup, args.iters, nhwc=nhwc, cuda_graph=args.cuda_graph)
            vram = process_vram_gb()  # + this one session: ORT arena + cuDNN workspaces
            finite = bool(torch.isfinite(bound.y).all())
            del bound
            release()
            ms_e2e = bench_end_to_end(graphs[(h, w)][1], x, args.warmup, args.iters, nhwc=nhwc)
            s_gpu, s_e2e = stats(ms_gpu), stats(ms_e2e)
            print(f"\n  {w}x{h}: {gflops:.0f} GFLOP per frame -> {gflops / s_gpu['median']:.1f} TFLOP/s achieved (median) | outputs finite: {finite} | "
                  f"process VRAM {vram:.2f} GB (before the sessions {base:.2f} GB)", flush=True)
            print_latency([("GPU path (IOBinding)", s_gpu), ("end to end (host numpy)", s_e2e)])
            ok = s_gpu["mean"] < TARGETS_MS[h] if h in TARGETS_MS else None
            print(f"    target < {TARGETS_MS[h]} ms: {'MET' if ok else 'NOT MET'} (mean {s_gpu['mean']:.2f} ms = {s_gpu['mean'] / TARGETS_MS[h]:.1f}x the target)"
                  if ok is not None else "    no blueprint latency target at this size (it is the validation / viewer resolution)", flush=True)
            summary.append((h, w, s_gpu, s_e2e, vram, vram - base, ok))
            if args.sweep and (h, w) == sizes[0]:
                print("\n  provider / precision sweep at this resolution (15 warm-up + 100 timed, median ms):", flush=True)
                with tempfile.TemporaryDirectory() as tmp:
                    io32 = Path(tmp) / "io32.onnx"
                    to_fp16(onnx.load(str(graphs[(h, w)][0])), io32, meta, keep_io_types=True)
                    for label, path, o in (("fp32 graph, NCHW", graphs[(h, w)][0], {"nhwc": False}),
                                           ("fp16 graph, NCHW", graphs[(h, w)][1], {"nhwc": False}),
                                           ("fp16 graph, NHWC", graphs[(h, w)][1], {"nhwc": True}),
                                           ("fp16 graph, NHWC + CUDA graph", graphs[(h, w)][1], {"nhwc": True, "cuda_graph": True}),
                                           ("fp16 graph, fp32 I/O, NHWC", io32, {"nhwc": True})):
                        try:
                            ms = bench_iobinding(path, h, w, x, 15, 100, **o)[0]  # the session is dropped at once, so release() can free it
                            print(f"    {label:32s}{np.median(ms):8.2f}  (mean {np.mean(ms):.2f}, min {np.min(ms):.2f})", flush=True)
                        except Exception as exc:  # noqa: BLE001 - a provider option may be unsupported; report and continue
                            print(f"    {label:32s} failed: {str(exc)[:100]}", flush=True)
                        release()
            release()
        print("\nsummary:", flush=True)
        for h, w, s_gpu, s_e2e, vram, ort_gb, ok in summary:
            verdict = "no blueprint target" if ok is None else f"target {TARGETS_MS[h]} ms {'MET' if ok else 'NOT MET'}"
            print(f"  {w}x{h}: GPU path mean {s_gpu['mean']:.2f} ms (p99 {s_gpu['p99']:.2f}) = {s_gpu['fps']:.1f} FPS | end to end mean {s_e2e['mean']:.2f} ms | "
                  f"process VRAM {vram:.2f} GB, of it the ORT session +{ort_gb:.2f} GB | {verdict}")


if __name__ == "__main__":
    main()
