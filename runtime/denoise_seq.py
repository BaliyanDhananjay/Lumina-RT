"""LuminaRT standalone sequence denoiser: multi-layer EXR passes + meta.json in, clean frames out. No Blender needed.

Input directory (what scripts/render_and_denoise.py writes; the layout of dataset/<split>/seq_XXXX):
    frame_0000_seedA.exr ...   one multi-part Cycles EXR per frame with the parts Combined, Depth, Normal (WORLD space), Vector,
                               Diffuse Color and Glossy Color (Environment is optional); albedo = Diffuse + Glossy colour
    frame_0000_ref.exr ...     optional high-SPP references; when present PSNR / SSIM are reported (the validation protocol)
    meta.json                  frames_rendered (or seq_len) and camera_world_to_view: one 3x3 world->camera rotation per frame, which
                               turns the Normal pass into view space (see data_gen/generate_scenes.view_rotation). Optional
                               blender_frames: the Blender frame number of every file, used for the output names and --cut-frames (a
                               gap in them, e.g. 1, 3, 5, resets the history). Optional working_space: the colour space of the passes
                               (recorded; a warning when it is not Linear Rec.709, nothing is converted). Optional auto_cut_frames:
                               the frames where the bridge saw the active camera change (their history reset is reported as camera_change)
Output directory:
    denoised_XXXX.exr          linear 32-bit float RGB (remodulated radiance, ready for grading / compositing), clamped to >= 0.0: the
                               remodulation (exp(out) - 1) * albedo dips below zero in dark regions; the raw count / minimum are in report.json
    denoised_XXXX.png          ACES filmic + sRGB (train.display) at one exposure for the whole sequence
    noisy_XXXX.png             the 1-SPP input at that very exposure (--save-noisy-png, off by default): the "before" of a before / after wipe
    compare_XXXX.png, compare.mp4 | compare.gif    side by side 1-SPP input | LuminaRT (--save-compare; MP4 needs ffmpeg on PATH,
                               otherwise, or when ffmpeg fails, a GIF of at most 120 frames and 960 px width is written)
    report.json                paths, resolution, graph / checkpoint metadata, working space, timings, VRAM, history resets (cut /
                               camera_change / gap / nonfinite_reset / runaway_reset), a status ("ok" | "warning") with its warnings, the
                               stability counters (non-finite values replaced, pixels limited by the ceiling / run away, largest radiance
                               written, raw minimum), negative-radiance counts, exposure, metrics

Everything the network sees comes from runtime/denoiser_engine.py (the very same loader, demodulation, warp, mask and remodulation as
training and validation). The frames are streamed (one decoded frame in flight), so sequences of any length run in constant memory.
  * The graphs are STATIC (512x512, 1280x720, 1920x1080): frames of another size are rejected, never resized.
  * A single frame has no history: it is denoised exactly like frame 0 (history = its own noisy input, mask 0). Longer sequences run the
    recurrence for as many frames as given (the model was trained on 8; --cut-frames resets the history at scene cuts, and so does a gap
    in the frame numbers: frames 1, 3, 5 are not temporal neighbours, so every one of them starts a new history).
  * World-background (sky) pixels never use the history (--sky-history reset, the default): Cycles writes ZERO motion vectors on the
    background even while the camera moves, so a recurrent history there is warped with zero motion and a gradient sky smears more with
    every frame (measured on the unseen test scene: sky error x70 after 16 frames, geometry unaffected). Those pixels get a motion of
    FLOW_OUT pixels, which sends their reprojection out of the frame: the engine's border padding then fills their history input with one
    constant (the previous output's bottom-right corner pixel) and the disocclusion mask is 0, so the network gets mask 0 plus a constant
    history there. That is close to, but not identical with, the cases it was trained on (frame 0: history = the pixel's own noisy value;
    disocclusion: a warped neighbour), so it is validated rather than guaranteed: the 20 validation scenes (both noise seeds, 320 frames)
    score 26.977 dB / 0.649 with it against 26.961 / 0.644 without. --sky-history keep
    gives the plain engine behaviour (what runtime/viewer.py and denoiser_engine.py --smoke always use).
  * Non-finite input values are replaced before the network sees them (radiance / albedo / normal / motion -> 0, depth -> far; Cycles
    itself drops NaN samples) and finite extremes are clamped (radiance 1e30: the demodulating division overflows float32 near 1e36;
    |motion| 1e5 px). The engine's stability guard (runtime/denoiser_engine.py, v3.0.1) then limits every output that used the history to a
    ceiling set by the frame's own 1-SPP samples and replaces a non-finite network output by the noisy input (never by a placeholder such as 1e30), dropping the
    history, so NaN / Inf / runaway values never reach a file or the next frame. What it did is counted in report.json ("stability") and any
    non-finite value, runaway or corrupt input turns the status into "warning" and is printed at the end of the run. The metrics and PNGs
    limit what they display to 1e6 radiance (the display transform is saturated far below that, but overflows float32 near 1e19), so one
    extreme pixel can never turn a whole-run PSNR into nan: such frames are flagged instead.
    Finite pixels (black albedo, emissive surfaces, fireflies, sky at depth 30) take the normal path: black albedo and sky use the
    albedo guard, depth is clamp(Z, 0, 30) / 30, and the motion of a frame that starts a history is never read.
  * The PNGs use ONE exposure for the whole sequence (no flicker): --exposure auto scales the geometric-mean luminance of the first LIT
    frame's denoised output to 0.18, a number scales as rendered. A frame is lit when the mean luminance of its 1-SPP input (every pixel
    capped at 1.0, so a single 1e6 firefly counts as one white pixel) exceeds LIT_LUMINANCE = 1e-4, the epsilon of the geometric mean
    itself: the exposure is not keyed on a black first frame or the start of a fade-in (the network lifts a black input to a mean luminance
    of about 0.03, and keying on that gave an exposure ~75x too high for the rest of the shot on validation scene seq_0019). The PNGs and
    compare panels of the frames before the lock are written when it locks, from their linear EXRs, with the same exposure; when every
    frame is black the exposure is 1.0.
    Metrics against references use train.validate's per-reference exposure instead.

Usage (project root):
    RT\\Scripts\\python.exe runtime\\denoise_seq.py --input dataset\\val\\seq_0019 --output out\\seq19 --save-compare
    RT\\Scripts\\python.exe runtime\\denoise_seq.py --input shot_passes --output shot_clean --onnx 720p --cut-frames 25,61
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_gen"))
sys.path.insert(0, str(ROOT / "src"))      # train (display transform, metrics) is imported lazily
sys.path.insert(0, str(ROOT / "runtime"))  # denoiser_engine
from check_dataset import check_meta  # noqa: E402
from verify_exr import DEPTH_FAR, REQUIRED_CHANNELS, inspect_exr, load_exr  # noqa: E402

PRESETS = {  # name -> (width, height, graph file in checkpoints/): the three static graphs of src/export_onnx.py
    "512": (512, 512, "luminart_512_fp16.onnx"),
    "720p": (1280, 720, "luminart_720p_fp16.onnx"),
    "1080p": (1920, 1080, "luminart_1080p_fp16.onnx"),
}
DEFAULT_ONNX = ROOT / "checkpoints" / PRESETS["512"][2]
PROTECTED_DIRS = ("dataset", "checkpoints", "runs")  # outputs are refused here (and in the configured data.dataset_dir)
RADIANCE_MAX = 1e30  # finite radiance above this is clamped (the demodulating division overflows float32 near 1e36)
DISPLAY_RADIANCE_MAX = 1e6  # PNGs and metrics show at most this radiance (ACES + sRGB is saturated far below it; its polynomial overflows near 1e19)
FALLBACK_RADIANCE_MAX = 100.0  # the last-resort fallback for a non-finite output pixel that still reaches this tool: its own input, at most this bright
FLOW_MAX = 1e5       # |motion| in pixels; anything beyond lies outside every frame anyway
FLOW_OUT = 1e4       # motion that sends a pixel's history out of the frame: the disocclusion mask is 0 there (see the sky bullet above)
GIF_MAX_FRAMES, GIF_MAX_WIDTH = 120, 960
LIT_LUMINANCE = 1e-4        # --exposure auto waits for the first frame whose input mean luminance (pixels capped at 1.0) exceeds this
WORKING_SPACE = "Linear Rec.709"  # the scene-linear space of the training data (Blender's default); anything else is warned about
RESET_LOG_MAX = 20          # history resets printed one by one (all of them are in report.json)


class InputError(Exception):
    """A problem with the user's input or arguments: reported as one clear message, without a traceback."""


# --------------------------------------------------------------------------- #
# arguments and input validation (no torch, no GPU)
# --------------------------------------------------------------------------- #
def parse_frame_list(text):
    """'9, 17' -> [9, 17] (sorted, unique)."""
    try:
        return sorted({int(tok) for tok in text.replace(",", " ").split()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a comma-separated list of integers, got {text!r}") from None


def exposure_arg(text):
    """'auto' or a positive number."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a positive number, got {text!r}") from None
    if not (value > 0 and np.isfinite(value)):
        raise argparse.ArgumentTypeError(f"the exposure must be positive and finite, got {text!r}")
    return value


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Denoise a sequence of multi-layer Cycles EXRs (+ meta.json) with LuminaRT.")
    ap.add_argument("--input", required=True, help="folder with frame_XXXX_seedA.exr files and meta.json")
    ap.add_argument("--output", required=True, help="folder for the denoised frames and report.json (created)")
    ap.add_argument("--onnx", default=str(DEFAULT_ONNX.relative_to(ROOT)),
                    help="static graph of the frame size: a path or a preset name (512, 720p, 1080p); default %(default)s")
    ap.add_argument("--cut-frames", type=parse_frame_list, default=[], metavar="LIST",
                    help="comma list of frame numbers that start a new shot (history reset): the numbers in the output names "
                         "(Blender frame numbers when meta.json has blender_frames, else the file indices)")
    ap.add_argument("--spatial-only", action="store_true", help="no temporal history (every frame is denoised like frame 0)")
    ap.add_argument("--sky-history", choices=("reset", "keep"), default="reset",
                    help="world-background pixels: 'reset' = never reproject them (Cycles writes zero motion vectors on the background, "
                         "so a moving camera smears a gradient sky more with every frame); 'keep' = use the history there too")
    ap.add_argument("--save-exr", action=argparse.BooleanOptionalAction, default=True, help="denoised_XXXX.exr (default on)")
    ap.add_argument("--save-png", action=argparse.BooleanOptionalAction, default=True, help="denoised_XXXX.png (default on)")
    ap.add_argument("--save-compare", action="store_true", help="side-by-side 1-SPP | LuminaRT PNGs and an MP4 (ffmpeg) or GIF")
    ap.add_argument("--save-noisy-png", action="store_true", help="noisy_XXXX.png: the 1-SPP input at the same exposure as denoised_XXXX.png "
                                                                  "(default off; the web UI's before / after wipe shows these)")
    ap.add_argument("--exposure", type=exposure_arg, default="auto",
                    help="PNG / comparison exposure: 'auto' = the geometric-mean luminance of the first denoised frame to 0.18 "
                         "(one value for the whole sequence, no flicker), or a multiplier such as 1.0 (as rendered)")
    ap.add_argument("--fps", type=float, default=24.0, help="frame rate of compare.mp4 / compare.gif (default %(default)s)")
    ap.add_argument("--allow-protected-output", action="store_true", help="allow --output inside dataset/, checkpoints/ or runs/")
    args = ap.parse_args(argv)
    if not args.fps > 0:
        ap.error("--fps must be positive")
    return args


def available_graphs():
    return ", ".join(f"{name} = {w}x{h} ({'present' if (ROOT / 'checkpoints' / f).exists() else 'NOT exported'}: checkpoints/{f})"
                     for name, (w, h, f) in PRESETS.items())


def resolve_onnx(value):
    """A preset name (512, 720p, 1080p) or a path -> the .onnx file."""
    if str(value) in PRESETS:
        return ROOT / "checkpoints" / PRESETS[str(value)][2]
    path = Path(value)
    return path if path.is_absolute() else (Path.cwd() / path if (Path.cwd() / path).exists() else ROOT / path)


def graph_info(path):
    """Static size, precision, size on disk, sha256 and the luminart.* metadata of a LuminaRT graph, read without any GPU session."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"{path} not found; export the graphs with  RT\\Scripts\\python.exe src\\export_onnx.py  (available presets: "
                         f"{available_graphs()})")
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    inp = model.graph.input[0] if model.graph.input else None
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim] if inp is not None else []
    if inp is None or inp.name != "features" or len(dims) != 4 or dims[1] != 14 or min(dims) <= 0:
        raise InputError(f"{path.name} is not a static LuminaRT graph (input 'features' [1, 14, H, W] expected, found "
                         f"{inp.name if inp is not None else None} {dims})")
    return {"path": str(path), "name": path.name, "height": dims[2], "width": dims[3],
            "precision": {10: "FP16", 1: "FP32"}.get(inp.type.tensor_type.elem_type, "other"), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metadata": {p.key: p.value for p in model.metadata_props}}


def resolution_message(width, height, graph):
    match = [name for name, (w, h, _) in PRESETS.items() if (w, h) == (width, height)]
    lines = [f"the input frames are {width}x{height} but {graph['name']} is a static graph for {graph['width']}x{graph['height']} "
             f"(expected height x width = {graph['height']} x {graph['width']}, the frames are {height} x {width}); frames are never "
             "resized or cropped because that would distort them.",
             f"available static graphs: {available_graphs()}"]
    lines.append(f"use  --onnx {match[0]}  for these frames" if match else
                 "none of them matches: re-render at one of those sizes (scripts/render_and_denoise.py --res does this) or export a graph "
                 "for this size with src/export_onnx.py")
    return "\n  ".join(lines)


@dataclass
class SeqInfo:
    dir: Path
    meta: dict
    n: int
    labels: list      # the frame numbers of the output names: meta["blender_frames"], else the file indices 0 .. n - 1
    width: int
    height: int
    frames: list      # frame_XXXX_seedA.exr paths
    refs: list        # frame_XXXX_ref.exr path or None per frame


def read_sequence(input_dir):
    """Validate an input folder (files, meta.json, rotations, passes, one resolution) from the headers alone -> SeqInfo."""
    d = Path(input_dir)
    if not d.is_dir():
        raise InputError(f"--input {d} is not a directory (expected a folder of frame_XXXX_seedA.exr files and meta.json)")
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        raise InputError(f"{meta_path} is missing: it holds camera_world_to_view, the per-frame world->camera rotation that turns the "
                         "world-space Normal pass into the view-space normals the network was trained on. scripts/render_and_denoise.py "
                         "writes it (README: Use Your Own Blender Scene / EXRs).")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise InputError(f"{meta_path} is not a valid meta.json ({exc})") from exc
    if not isinstance(meta, dict):  # e.g. a list: meta.get() below would end in a traceback
        raise InputError(f"{meta_path} is not a valid meta.json: a JSON object with frames_rendered and camera_world_to_view is "
                         f"expected, found a JSON {type(meta).__name__}")
    try:
        n = int(meta.get("frames_rendered", meta.get("seq_len", 0)))
        rot = list(meta.get("camera_world_to_view") or [])
        problems = check_meta({**meta, "seq_len": n, "frames_rendered": n, "camera_world_to_view": rot[:n]}, n) if n >= 1 else []
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError(f"{meta_path} is not a valid meta.json ({exc})") from exc
    if n < 1:
        raise InputError(f"{meta_path} lists no frames (frames_rendered / seq_len = {meta.get('frames_rendered', meta.get('seq_len'))})")
    if problems:
        raise InputError(f"{meta_path}: " + "; ".join(problems))
    frames = [d / f"frame_{t:04d}_seedA.exr" for t in range(n)]
    missing = [p.name for p in frames if not p.is_file()]
    if missing:
        found = sorted(p.name for p in d.glob("*.exr"))[:4]
        raise InputError(f"{len(missing)} of the {n} frames listed in {meta_path.name} are missing in {d}: {missing[:4]}"
                         f"{'...' if len(missing) > 4 else ''} (found EXR files: {found or 'none'}; the layout is frame_XXXX_seedA.exr)")
    size = None
    for path in frames:
        try:
            width, height, channels = inspect_exr(path)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        absent = [c for c in REQUIRED_CHANNELS if c not in channels]
        if absent:
            raise InputError(f"{path.name} lacks the pass channel(s) {absent}; render with the Combined, Depth, Normal, Vector, Diffuse "
                             f"Color and Glossy Color passes (found: {sorted(channels)})")
        if size is None:
            size = (width, height)
        elif (width, height) != size:
            raise InputError(f"{path.name} is {width}x{height} but frame 0 is {size[0]}x{size[1]}: every frame of a sequence needs "
                             "the same resolution")
    blender_frames = meta.get("blender_frames")
    try:
        labels = list(range(n)) if blender_frames is None else [int(x) for x in blender_frames]
    except (ValueError, TypeError, OverflowError):
        raise InputError(f"{meta_path.name}: blender_frames must be a list of {n} integer frame numbers, found {blender_frames!r:.80}") from None
    if len(labels) != n or len(set(labels)) != n:
        raise InputError(f"{meta_path.name}: blender_frames must list {n} distinct frame numbers, found {len(labels)} "
                         f"({len(set(labels))} distinct)")
    refs = [p if p.is_file() else None for p in (d / f"frame_{t:04d}_ref.exr" for t in range(n))]
    return SeqInfo(d, meta, n, labels, size[0], size[1], frames, refs)


def check_resolution(info, graph):
    if (info.width, info.height) != (graph["width"], graph["height"]):
        raise InputError(resolution_message(info.width, info.height, graph))


def resolve_cuts(cut_labels, labels):
    """Frame numbers (the labels of the output names) -> file indices; an unknown number is an error, never ignored."""
    index = {label: i for i, label in enumerate(labels)}
    unknown = [c for c in cut_labels if c not in index]
    if unknown:
        raise InputError(f"--cut-frames {unknown}: not frames of this sequence (it has frames {labels[0]} .. {labels[-1]}"
                         f"{'' if labels == list(range(labels[0], labels[0] + len(labels))) else ', ' + str(labels)})")
    return sorted({index[c] for c in cut_labels})


def reset_reason(t, labels, cuts, camera_changes=()):
    """Why the history restarts before file t, or None when it does not: 'cut' (--cut-frames), 'camera_change' (such a cut where the bridge
    saw the active camera switch) or 'gap' (the frame number does not follow its predecessor's, e.g. 1, 3, 5: not temporal neighbours)."""
    if t == 0:  # a cut at the first frame changes nothing
        return None
    if t in cuts:
        return "camera_change" if labels[t] in camera_changes else "cut"
    return "gap" if labels[t] != labels[t - 1] + 1 else None


def camera_change_frames(meta):
    """The Blender frame numbers meta.json lists in auto_cut_frames (the bridge's camera switches); anything malformed is ignored."""
    try:
        return {int(x) for x in meta.get("auto_cut_frames") or []}
    except (TypeError, ValueError, OverflowError):
        return set()


def working_space_of(meta):
    """meta.json's working_space as a string (None when absent) and a warning text when it is not the Linear Rec.709 of the training data."""
    value = meta.get("working_space")
    if value is None:
        return None, None
    value = value if isinstance(value, str) else str(value)
    if value.strip().casefold() == WORKING_SPACE.casefold():
        return value, None
    return value, (f"the passes are in the working space {value!r}, not {WORKING_SPACE!r} that LuminaRT was trained on: nothing is converted, "
                   f"so the denoised colours are only right if the passes really are {WORKING_SPACE} (convert them first otherwise)")


def _plain(path):
    """str(path), case-folded on Windows and without the Win32 namespace prefix (\\\\?\\C:\\x -> C:\\x, \\\\?\\UNC\\host\\s -> \\\\host\\s)."""
    text = str(path)
    for prefix, plain in (("\\\\?\\UNC\\", "\\\\"), ("\\\\?\\", ""), ("\\\\.\\", "")):
        if text.startswith(prefix):
            text = plain + text[len(prefix):]
            break
    return os.path.normcase(text)


def _same_file(a, b):
    """os.path.samefile that answers False instead of raising, and never matches on a zero file index (filesystems that have none)."""
    try:
        return os.stat(a).st_ino != 0 and os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _inside(child, parent):
    """True when `child` is `parent` or lies below it: by path text and, for every ancestor of `child` that exists, by identity
    (os.path.samefile). The identity check sees through what two path strings do not show: \\\\?\\ prefixes, \\\\localhost\\C$ shares,
    junctions, subst drives and 8.3 names. A folder that does not exist yet is judged through its nearest existing ancestor."""
    child = Path(child)
    if Path(_plain(child)).is_relative_to(_plain(parent)):
        return True
    return any(_same_file(ancestor, parent) for ancestor in (child, *child.parents))


def protected_dirs():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))["data"]["dataset_dir"]
    return [ROOT / name for name in PROTECTED_DIRS] + [ROOT / cfg]


def check_output_dir(path, *, allow_protected=False, what="--output"):
    """The resolved output folder, or InputError when it lies in dataset/, checkpoints/ or runs/ (unless allowed) or is a file."""
    out = Path(path).resolve()
    if out.exists() and not out.is_dir():
        raise InputError(f"{what} {out} exists and is not a directory")
    if not allow_protected:
        for prot in protected_dirs():
            if _inside(out, prot.resolve()):
                raise InputError(f"refusing to write {what} {out}: it lies inside {prot.resolve()}, which holds the training data / "
                                 "checkpoints / run logs (pass --allow-protected-output to override)")
    return out


def check_no_input_overwrite(out_dir, planned_names, input_paths):
    """InputError when a file the run will write is one of its input files; compared by identity too, so another path to the same folder counts."""
    inputs = [Path(p) for p in input_paths]
    names = {_plain(p.resolve()) for p in inputs}
    clash = []
    for name in planned_names:
        target = Path(out_dir) / name
        if _plain(target.resolve()) in names or any(_same_file(target, p) for p in inputs):
            clash.append(name)
    if clash:
        raise InputError(f"refusing to overwrite input files: {clash}")


# --------------------------------------------------------------------------- #
# frame sanitation, output writers
# --------------------------------------------------------------------------- #
def sanitize_frame(frame):
    """A Frame whose five network inputs hold only finite values: NaN / Inf -> 0 (depth -> 1 = far), radiance clamped to RADIANCE_MAX
    and motion to +-FLOW_MAX. -> (Frame, {"nonfinite": {field: number replaced}, "clamped": number of finite values clamped})."""
    import torch
    rules = (("noisy", 0.0, None, RADIANCE_MAX), ("albedo", 0.0, None, None), ("normal", 0.0, None, None),
             ("depth", 1.0, None, None), ("flow", 0.0, -FLOW_MAX, FLOW_MAX))
    fixed, nonfinite, clamped = {}, {}, 0
    for name, fill, low, high in rules:
        t = getattr(frame, name)
        bad = ~torch.isfinite(t)
        nonfinite[name] = int(bad.sum())
        if nonfinite[name]:
            t = torch.where(bad, t.new_full((), fill), t)
        if low is not None or high is not None:
            over = torch.zeros_like(t, dtype=torch.bool)
            if low is not None:
                over |= t < low
            if high is not None:
                over |= t > high
            clamped += int(over.sum())
            t = t.clamp(min=low, max=high)
        fixed[name] = t
    return replace(frame, **fixed), {"nonfinite": nonfinite, "clamped": clamped}


def background_mask(frame):
    """[H, W] bool: the world background (sky) of a Frame, by the engine's own definition (view-space normal ~ 0) and far depth."""
    return (frame.normal.norm(dim=0) < 0.5) & (frame.depth[0] >= 1.0 - 1e-6)


def reset_background_history(frame):
    """A Frame whose background pixels get a motion of FLOW_OUT pixels, which sends their reprojection out of the frame. The engine then
    fills their history input with ONE constant (border padding: the previous output's bottom-right corner pixel) and gives them
    disocclusion mask 0, so the output there is the spatially denoised noisy value. Cycles writes zero motion vectors on the world
    background even while the camera moves, so a history that was warped with that zero motion would smear a gradient sky more with every
    frame. A mask-0 pixel with a constant history is close to, not identical with, the cases the network was trained on (frame 0:
    history = the pixel's own noisy value; disocclusion: a warped neighbour); the validation scenes score no worse with it."""
    import torch
    sky = background_mask(frame)
    flow = torch.where(sky[None], frame.flow.new_full((), FLOW_OUT), frame.flow)
    return replace(frame, flow=flow), int(sky.sum())


def write_exr(path, rgb):
    """float32 [H, W, 3] -> scanline ZIP OpenEXR, written beside the target and renamed so a file under its name is always complete."""
    import OpenEXR
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial.exr")
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": np.ascontiguousarray(rgb, np.float32)}) as f:
        f.write(str(tmp))
    os.replace(tmp, path)


def read_exr_rgb(path):
    """float32 [H, W, 3] from a file written by write_exr."""
    import OpenEXR
    return np.array(OpenEXR.File(str(path)).parts[0].channels["RGB"].pixels, dtype=np.float32)


def mean_luminance(rgb):
    """Mean Rec.709 luminance of a linear [3, H, W] tensor with every pixel capped at 1.0: a single firefly (1e6) counts as one white pixel,
    so it cannot make a black frame look lit (the plain mean of one such pixel in 512x512 is 3.8, the capped one 3.8e-6)."""
    import train as T
    luma = (rgb * rgb.new_tensor(T.LUMA).view(3, 1, 1)).sum(0)
    return float(luma.clamp(0.0, 1.0).mean())


def display_safe(linear):
    """(linear [3, H, W] limited to what the display transform and the metrics can take, whether anything had to be changed): NaN -> 0, +-Inf and
    everything above DISPLAY_RADIANCE_MAX -> that, negatives -> 0 (the display clamps at 0 anyway)."""
    import torch
    extreme = bool((~torch.isfinite(linear)).any()) or bool((linear > DISPLAY_RADIANCE_MAX).any())
    return torch.nan_to_num(linear, nan=0.0, posinf=DISPLAY_RADIANCE_MAX, neginf=0.0).clamp(0.0, DISPLAY_RADIANCE_MAX), extreme


def write_png(path, rgb8):
    from PIL import Image
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial.png")
    Image.fromarray(rgb8).save(tmp, format="PNG")
    os.replace(tmp, path)


def side_by_side(left, right, titles, frame_label):
    """Two uint8 [H, W, 3] images side by side with a title bar -> PIL image."""
    from PIL import Image, ImageDraw
    import train as T
    h, w = left.shape[:2]
    bar = max(24, h // 24)
    canvas = Image.new("RGB", (2 * w, h + bar), (18, 18, 18))
    draw, font = ImageDraw.Draw(canvas), T._font(max(14, bar - 8))
    for x, title in ((8, titles[0]), (w + 8, titles[1])):
        draw.text((x, 3), title, fill=(235, 235, 235), font=font)
    tag = f"frame {frame_label}"
    draw.text((2 * w - 8 - draw.textlength(tag, font=font), 3), tag, fill=(160, 160, 160), font=font)
    canvas.paste(Image.fromarray(left), (0, bar))     # the panels go on LAST: a title taller than its bar (the descenders at 1080p) must not touch their first rows
    canvas.paste(Image.fromarray(right), (w, bar))
    return canvas


def compare_panels(image, width, height):
    """The two panels of a compare_XXXX.png of `width` x `height` frames -> (left, right) uint8 [height, width, 3] arrays: the inverse of side_by_side
    (a title bar of image.height - height pixels on top, the 1-SPP input on the left, LuminaRT on the right). The web UI recovers the exposure-exact
    'before' frame of older outputs (no noisy_XXXX.png) from it."""
    arr = np.asarray(image.convert("RGB"))
    bar = arr.shape[0] - height
    if bar < 0 or arr.shape[1] != 2 * width:
        raise InputError(f"a {image.width}x{image.height} image is not a compare panel of {width}x{height} frames")
    return arr[bar:bar + height, :width].copy(), arr[bar:bar + height, width:2 * width].copy()


def concat_list(names, fps):
    """The script of ffmpeg's concat demuxer for the compare frames `names` (bare file names, resolved next to the script): one `file` and
    one `duration` of 1 / fps per frame. The demuxer ignores the last duration, so the last file is listed once more (the encoder is told
    to stop after len(names) frames)."""
    quote = lambda name: "'" + name.replace("\\", "/").replace("'", "'\\''") + "'"  # no drive letters or backslashes: nothing else to escape
    lines = ["ffconcat version 1.0"]
    for name in names:
        lines += [f"file {quote(name)}", f"duration {1.0 / fps:.9f}"]
    lines.append(f"file {quote(names[-1])}")
    return "\n".join(lines) + "\n"


def encode_mp4(ffmpeg, out_dir, names, fps):
    """The compare frames `names` (the compare_XXXX.png THIS run wrote, in sequence order) -> compare.mp4 with ffmpeg (H.264, yuv420p, even
    size) through an explicit concat list: no stale compare_*.png of an earlier run is picked up and a gap in the frame numbers cannot end
    the video early (an image2 %04d pattern does both). Returns None on success or the error text."""
    out_dir = Path(out_dir)
    listing, partial = out_dir / "compare_frames.ffconcat", out_dir / "compare.partial.mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-frames:v", str(len(names)), "-r", f"{fps:g}", "-vf",
           "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(partial)]
    try:
        listing.write_text(concat_list(names, fps), encoding="utf-8")
        done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)  # stderr bytes never crash
        if done.returncode != 0:
            return (done.stderr.strip() or f"ffmpeg exited with {done.returncode}")[-400:]
        os.replace(partial, out_dir / "compare.mp4")
        return None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        listing.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def gif_frame(image):
    """A PIL image downscaled to at most GIF_MAX_WIDTH wide (so a GIF never holds full-size copies)."""
    from PIL import Image
    scale = min(1.0, GIF_MAX_WIDTH / image.width)
    return image if scale == 1.0 else image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


def write_gif(path, frames, fps):
    """Frames from gif_frame -> an endlessly looping GIF."""
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000.0 / fps), loop=0)


def write_compare_animation(out_dir, names, fps, ffmpeg=None, log=print):
    """compare.mp4 (when `ffmpeg` is given) or compare.gif from the compare PNGs this run wrote (`names`, in sequence order). When ffmpeg
    fails the GIF is written instead (up to GIF_MAX_FRAMES frames). -> (the file written or None, notes for the report)."""
    from PIL import Image
    out_dir, notes, failure = Path(out_dir), [], None
    if ffmpeg:
        err = encode_mp4(ffmpeg, out_dir, names, fps)
        if err is None:
            return "compare.mp4", notes
        failure = f"ffmpeg failed ({err})"
        log(f"warning: {failure}; compare.mp4 was not written" + ("; writing compare.gif instead" if len(names) <= GIF_MAX_FRAMES else ""))
    if len(names) > GIF_MAX_FRAMES:
        notes.append(f"{failure + ' and' if failure else 'no ffmpeg on PATH and'} more than {GIF_MAX_FRAMES} frames: no compare animation "
                     "(the compare_XXXX.png files are written)")
        return None, notes
    frames = []
    for name in names:
        with Image.open(out_dir / name) as image:
            frames.append(gif_frame(image.convert("RGB")))
    write_gif(out_dir / "compare.gif", frames, fps)
    if failure:
        notes.append(f"{failure}: compare.gif written instead")
    return "compare.gif", notes


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return None
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def _load_item(D, info, t, sky_history="reset"):
    """Worker thread: decode + sanitize frame t (and its reference, if any). -> (Frame, sanitation stats, reference tensor | None, note)."""
    import torch
    frame, fixes = sanitize_frame(D.load_frame(info.dir, info.meta, t, with_ref=False))
    if sky_history == "reset":
        frame, fixes["background_pixels"] = reset_background_history(frame)
    ref, note = None, None
    if info.refs[t] is not None:
        r = load_exr(info.refs[t])
        depth = np.clip(np.nan_to_num(r["depth"][..., 0], nan=DEPTH_FAR), 0.0, DEPTH_FAR) / DEPTH_FAR
        if r["noisy"].shape[:2] != tuple(frame.noisy.shape[-2:]):
            note = f"reference {info.refs[t].name} has another size: not scored"
        elif float(np.abs(depth - frame.depth[0].numpy()).max()) > 1e-3 / DEPTH_FAR:
            note = f"reference {info.refs[t].name} does not align with its frame (its depth differs): not scored"
        else:
            ref = torch.from_numpy(np.ascontiguousarray(np.clip(np.nan_to_num(r["noisy"], nan=0.0), -RADIANCE_MAX, RADIANCE_MAX).transpose(2, 0, 1)))
    return frame, fixes, ref, note


def _stream(loader, indices):
    """Yield (t, loader(t)) with the next frame decoded in a background thread while the caller works on the current one."""
    if not indices:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode") as pool:
        pending = pool.submit(loader, indices[0])
        for k, t in enumerate(indices):
            item = pending.result()
            if k + 1 < len(indices):
                pending = pool.submit(loader, indices[k + 1])
            yield t, item


def _atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run(args, engine=None, log=print):
    """Denoise args.input into args.output; returns (and writes) the report dict. `engine`: an existing DenoiserEngine to reuse (tests)."""
    t_run = time.perf_counter()
    info = read_sequence(args.input)
    graph_path = engine.path if engine is not None else resolve_onnx(args.onnx)
    graph = graph_info(graph_path)
    if engine is not None:
        graph["height"], graph["width"] = engine.graph_size
    check_resolution(info, graph)
    cuts = resolve_cuts(args.cut_frames, info.labels)
    out = check_output_dir(args.output, allow_protected=args.allow_protected_output)
    planned = ["report.json"] + [f"denoised_{lab:04d}.{ext}" for lab in info.labels for ext in ("exr", "png")] + \
        [f"noisy_{lab:04d}.png" for lab in info.labels] + [f"compare_{lab:04d}.png" for lab in info.labels] + ["compare.mp4", "compare.gif"]
    check_no_input_overwrite(out, planned, [*info.frames, *(r for r in info.refs if r), info.dir / "meta.json"])
    out.mkdir(parents=True, exist_ok=True)

    import torch
    import denoiser_engine as D  # imports torch first, then onnxruntime
    import train as T  # the display transform and metrics of training / validation
    if graph["width"] * graph["height"] >= 1280 * 720:
        log(f"note: the {graph['name']} graph needs ~{1.1 if graph['width'] < 1900 else 4.4:.1f} GB of VRAM for ONNX Runtime alone")
    own_engine = engine is None
    engine = engine or D.DenoiserEngine(graph_path, monitor_vram=True)
    engine.set_temporal(not args.spatial_only)
    engine.reset_history()
    mode = "spatial-only" if args.spatial_only else ("single frame (no history)" if info.n == 1 else "temporal")
    log(f"denoise_seq: {info.n} frame(s) {info.width}x{info.height} from {info.dir} -> {out} | {graph['name']} {engine.precision} on "
        f"{engine.providers[0]} | {mode}" + (f", sky history {args.sky_history}" if mode == "temporal" else "") +
        (f" | cuts at frames {[info.labels[i] for i in cuts]}" if cuts else ""))

    notes, announced = [], set()  # notes go to report.json and are printed at the end, except the ones already printed as a warning
    working_space, working_space_warning = working_space_of(info.meta)
    if working_space_warning:
        log(f"warning: {working_space_warning}")
        notes.append(working_space_warning)
        announced.add(working_space_warning)
    camera_changes, cut_set = camera_change_frames(info.meta), set(cuts)
    gaps = [info.labels[t] for t in range(1, info.n) if info.labels[t] != info.labels[t - 1] + 1]
    if gaps and mode == "temporal":
        notes.append(f"the frame numbers are not consecutive at frame(s) {gaps[:RESET_LOG_MAX]}{' ...' if len(gaps) > RESET_LOG_MAX else ''}: the "
                     "history is reset at each of them (a frame after a gap is not a temporal neighbour)")

    ffmpeg = shutil.which("ffmpeg") if args.save_compare and info.n > 1 else None
    resets, timings, wall, scores = [], [], [], []
    replaced = {k: 0 for k in ("noisy", "albedo", "normal", "depth", "flow")}
    clamped = bad_out_values = written_nonfinite = background_pixels = 0
    raw_negative = frames_negative = 0
    raw_min, max_written = float("inf"), 0.0
    stab = {"nonfinite_network_pixels": 0, "limited_pixels": 0, "limited_frames": 0, "runaway_pixels": 0, "runaway_frames": [], "extreme_frames": []}
    history_frames, compare_names = [], []
    expo = expo_frame = None
    deferred, late = [], []  # frames of a black start whose PNG / compare panel wait for the exposure to lock: (index, number, linear EXR)
    written = {"exr": 0, "png": 0, "compare": 0}
    if args.save_noisy_png:
        written["noisy_png"] = 0  # only with the flag: a default run's report.json keeps its keys
    any_png = args.save_png or args.save_compare or args.save_noisy_png
    spill = out / ".spill"  # --no-save-exr: the linear frames of such a black start, deleted at the end
    step = max(1, info.n // 40)

    def show(label, lin, noisy, exposure):
        """denoised_XXXX.png, noisy_XXXX.png and compare_XXXX.png of one frame at the sequence's exposure (linear [3, H, W] tensors on the engine's device)."""
        shown = T._uint8(T.display(display_safe(lin)[0][None], exposure)[0])
        if args.save_png:
            write_png(out / f"denoised_{label:04d}.png", shown)
            written["png"] += 1
        if args.save_noisy_png or args.save_compare:
            shown_noisy = T._uint8(T.display(display_safe(noisy)[0][None], exposure)[0])
            if args.save_noisy_png:
                write_png(out / f"noisy_{label:04d}.png", shown_noisy)
                written["noisy_png"] += 1
            if args.save_compare:
                image = side_by_side(shown_noisy, shown, ("1-SPP input", "LuminaRT"), label)
                image.save(out / f"compare_{label:04d}.png")
                compare_names.append(f"compare_{label:04d}.png")
                written["compare"] += 1

    def show_late(exposure):
        """The black start's PNGs / compare panels, now that the exposure is locked: from their linear EXRs and a fresh decode of the input."""
        for t_late, label_late, path in deferred:
            lin = torch.from_numpy(read_exr_rgb(path)).permute(2, 0, 1).contiguous().to(engine.device)
            noisy = sanitize_frame(D.load_frame(info.dir, info.meta, t_late, with_ref=False))[0].noisy.to(engine.device) if (args.save_compare or args.save_noisy_png) else None
            show(label_late, lin, noisy, exposure)
            late.append(label_late)
        deferred.clear()

    try:
        for t, (frame, fixes, ref, note) in _stream(lambda i: _load_item(D, info, i, args.sky_history), list(range(info.n))):
            t0 = time.perf_counter()
            label = info.labels[t]
            if note:
                notes.append(note)
            for k, v in fixes["nonfinite"].items():
                replaced[k] += v
            clamped += fixes["clamped"]
            background_pixels += fixes.get("background_pixels", 0)
            reason = reset_reason(t, info.labels, cut_set, camera_changes)
            if reason:
                engine.reset_history()
                resets.append({"frame": label, "reason": reason})
                if len(resets) <= RESET_LOG_MAX:
                    log(f"  history reset at frame {label}: {reason}")
            res = engine.denoise(frame)
            if res.history_used:
                history_frames.append(label)
            g = res.guard    # what the engine's stability guard did to this frame (it has already dropped the history where it says so)
            if g is not None:
                bad_out_values += g.nonfinite_values
                stab["nonfinite_network_pixels"] += g.nonfinite_pixels
                if g.limited_pixels:
                    stab["limited_pixels"] += g.limited_pixels
                    stab["limited_frames"] += 1
                if g.runaway_pixels:
                    stab["runaway_pixels"] += g.runaway_pixels
                    stab["runaway_frames"].append(label)
                if g.history_dropped:
                    resets.append({"frame": label, "reason": g.history_dropped, "after_this_frame": True})
                    if len(resets) <= RESET_LOG_MAX:
                        log(f"  history reset after frame {label}: {g.history_dropped}")
                    notes.append(f"frame {label}: " + (f"{g.nonfinite_pixels} non-finite network output pixel(s) replaced by the noisy input" if g.nonfinite_pixels else
                                                       f"{g.runaway_pixels} pixel(s) ran away (more than {D.RUNAWAY_RATIO:g}x above their ceiling)") +
                                 "; the history is dropped after this frame")
            linear = res.linear
            bad_lin, bad_log = int((~torch.isfinite(linear)).sum()), int((~torch.isfinite(res.log)).sum())
            if bad_lin or bad_log:  # the last line of defence (the engine's guard makes this unreachable): nothing non-finite is ever written
                bad_out_values += bad_lin + bad_log
                stab["nonfinite_network_pixels"] += int((~torch.isfinite(linear)).any(0).sum())
                fallback = torch.nan_to_num(res.inputs.noisy, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, FALLBACK_RADIANCE_MAX)
                linear = torch.where(torch.isfinite(linear), linear, fallback)
                if bad_log:
                    engine.reset_history()
                    resets.append({"frame": label, "reason": "nonfinite_reset", "after_this_frame": True})
                notes.append(f"frame {label}: {bad_lin + bad_log} non-finite output value(s) replaced")
            lowest = float(linear.min())
            raw_min = min(raw_min, lowest)
            if lowest < 0.0:  # (exp(out) - 1) * albedo dips below zero in dark regions: the output radiance is clamped, the raw numbers go to the report
                raw_negative += int((linear < 0.0).sum())
                frames_negative += 1
                linear = linear.clamp(min=0.0)  # the history (res.log) is untouched; display() clamps at 0 as well, so PNGs and metrics do not change
            max_written = max(max_written, float(linear.max()))
            timings.append(res.timings)

            if expo is None:  # the exposure: a number as given, or the first LIT frame's denoised geometric-mean luminance at mid grey
                if args.exposure != "auto":
                    expo = torch.tensor(float(args.exposure), device=linear.device).view(1, 1, 1, 1)
                elif mean_luminance(res.inputs.noisy) > LIT_LUMINANCE:
                    expo, expo_frame = T.exposure_from_reference(display_safe(linear)[0][None]), label
            waiting = expo is None and any_png  # a black start: its PNG / compare panel follow once the exposure locks
            if args.save_exr or waiting:
                arr = linear.permute(1, 2, 0).contiguous().cpu().numpy()
                if args.save_exr:
                    target = out / f"denoised_{label:04d}.exr"
                    written_nonfinite += int((~np.isfinite(arr)).sum())
                else:
                    spill.mkdir(exist_ok=True)
                    target = spill / f"denoised_{label:04d}.exr"
                write_exr(target, arr)
                written["exr"] += int(args.save_exr)
                if waiting:
                    deferred.append((t, label, target))
            if expo is not None:
                show_late(expo)
                if any_png:
                    show(label, linear, res.inputs.noisy, expo)
            if ref is not None:  # validation protocol (train.validate): exposure from the reference, ACES + sRGB, PSNR / SSIM
                refg = ref.to(linear.device)[None]
                e = T.exposure_from_reference(refg)
                ref_d = T.display(refg, e)
                row = {"frame": label}
                for name, lin in (("noisy", res.inputs.noisy), ("denoised", linear)):
                    shown_lin, extreme = display_safe(lin)
                    d = T.display(shown_lin[None], e)
                    row[name] = {"psnr": float(T.psnr(d, ref_d)[0]), "ssim": float(T.ssim(d, ref_d)[0])}
                    if extreme and name == "denoised":
                        row["extreme_values"] = True    # something above 1e6 or non-finite was limited for this score: never hidden
                        stab["extreme_frames"].append(label)
                scores.append(row)
            wall.append((time.perf_counter() - t0) * 1e3)
            if t % step == 0 or t == info.n - 1:
                log(f"  [{t + 1:>{len(str(info.n))}}/{info.n}] frame {label}: engine {res.timings['total']:.1f} ms, wall {wall[-1]:.0f} ms")

        if expo is None:  # every frame is black: nothing to key the exposure on
            expo = torch.ones(1, 1, 1, 1, device=engine.device)
            notes.append(f"every frame is black (input mean luminance <= {LIT_LUMINANCE:g}): the auto exposure is 1.0 (as rendered)")
            show_late(expo)
    finally:
        shutil.rmtree(spill, ignore_errors=True)
    if late:
        log(f"  exposure {float(expo.flatten()[0]):.4g} " + (f"locked on frame {expo_frame}" if expo_frame is not None else "(fallback)") +
            f"; frame(s) {late[:RESET_LOG_MAX]}{' ...' if len(late) > RESET_LOG_MAX else ''} before it were black, written with it afterwards")
    if len(resets) > RESET_LOG_MAX:
        notes.append(f"{len(resets) - RESET_LOG_MAX} more history resets than the {RESET_LOG_MAX} printed: all are listed in report.json")

    compare = None
    if args.save_compare and info.n > 1:
        compare, animation_notes = write_compare_animation(out, compare_names, args.fps, ffmpeg, log)
        notes += animation_notes
    snap = engine.vram_snapshot()
    if own_engine:
        engine.vram.stop()
    metrics = None
    if scores:
        mean = lambda name, key: float(np.mean([s[name][key] for s in scores]))
        metrics = {"protocol": "train.validate: exposure from the 512-SPP reference, ACES filmic + sRGB, PSNR peak 1.0, SSIM 11x11 Gaussian",
                   "frames_scored": len(scores), "noisy": {"psnr": mean("noisy", "psnr"), "ssim": mean("noisy", "ssim")},
                   "denoised": {"psnr": mean("denoised", "psnr"), "ssim": mean("denoised", "ssim")}, "per_frame": scores}
    totals = [x["total"] for x in timings]
    resets_by_reason = {k: sum(1 for r in resets if r["reason"] == k) for k in ("cut", "camera_change", "gap", "nonfinite_reset", "runaway_reset")}
    warnings = []
    if sum(replaced.values()):
        warnings.append(f"{sum(replaced.values())} non-finite input value(s) were replaced before the network saw them (nan_inf.input_values_replaced)")
    if stab["nonfinite_network_pixels"]:
        warnings.append(f"{stab['nonfinite_network_pixels']} pixel(s) of the network output were non-finite and were replaced by the noisy input; "
                        f"the history was dropped after such a frame ({resets_by_reason['nonfinite_reset']} time(s))")
    if stab["runaway_pixels"]:
        warnings.append(f"{stab['runaway_pixels']} pixel(s) in {len(stab['runaway_frames'])} frame(s) ran away (more than {D.RUNAWAY_RATIO:g}x above their "
                        f"ceiling): frame(s) {stab['runaway_frames'][:RESET_LOG_MAX]}{' ...' if len(stab['runaway_frames']) > RESET_LOG_MAX else ''}")
    if written_nonfinite:
        warnings.append(f"{written_nonfinite} non-finite value(s) were written to the EXR files")
    if stab["extreme_frames"]:
        warnings.append(f"frame(s) {stab['extreme_frames'][:RESET_LOG_MAX]}: values above {DISPLAY_RADIANCE_MAX:g} radiance or non-finite were limited for the metrics")
    if not engine.stability_guard:
        warnings.append("the engine's stability guard is switched off (stability_guard=False): this is the unguarded v3.0.0 behaviour")
    status = "warning" if warnings else "ok"
    report = {
        "tool": "runtime/denoise_seq.py", "input_dir": str(info.dir), "output_dir": str(out), "frames": info.n,
        "frame_numbers": info.labels, "resolution": {"width": info.width, "height": info.height}, "working_space": working_space,
        "graph": graph, "execution_provider": engine.providers[0], "providers_registered": engine.providers,
        "precision": engine.precision, "mode": mode,
        "cut_frames": {"frame_numbers": [info.labels[i] for i in cuts], "file_indices": cuts}, "frame_number_gaps": gaps,
        "status": status, "warnings": warnings,
        "history_resets": resets,
        "frames_using_history": history_frames, "sky_history": args.sky_history, "background_pixels_without_history": background_pixels,
        "timing_ms": {"engine_total_per_frame": stats(totals), "ort_kernels_per_frame": stats([x["denoise"] for x in timings]),
                      "wall_per_frame_incl_io": stats(wall), "engine_fps_mean": 1000.0 / float(np.mean(totals)) if totals else None,
                      "run_seconds": time.perf_counter() - t_run},
        "vram_gb": {k: (None if v != v else v) for k, v in snap.items()},
        "nan_inf": {"input_values_replaced": replaced, "input_values_replaced_total": int(sum(replaced.values())),
                    "input_finite_values_clamped": clamped, "network_output_values_replaced": bad_out_values,
                    "nonfinite_values_in_written_exr": written_nonfinite},
        "stability": {
            "guard": {"enabled": bool(engine.stability_guard), "ceiling_window_px": D.CEILING_WINDOW, "ceiling_floor_radiance": D.CEILING_FLOOR,
                      "runaway_ratio": D.RUNAWAY_RATIO, "runaway_frame_fraction": D.RUNAWAY_FRAME_FRACTION,
                      "note": "ceiling_limited_*: an output pixel was held to the brightest 1-SPP sample of its own frame within +-4 px (per channel, "
                              "demodulated; nothing at or below ceiling_floor_radiance is touched): routine for HDR highlights, not an error. "
                              "runaway_clamped_*: the network's raw output was more than runaway_ratio x above that ceiling (a warning). "
                              "nonfinite_*: NaN / Inf values, counted where they were found; none is ever written."},
            "nonfinite_input_replaced": int(sum(replaced.values())),
            "nonfinite_network_replaced": stab["nonfinite_network_pixels"],
            "ceiling_limited_pixels": stab["limited_pixels"], "ceiling_limited_frames": stab["limited_frames"],
            "runaway_clamped_pixels": stab["runaway_pixels"], "runaway_frames": stab["runaway_frames"],
            "nonfinite_written_exr": written_nonfinite,
            "max_written_radiance": max_written, "min_raw_radiance": raw_min,
            "history_resets": resets_by_reason},
        "linear_output": {"raw_negative_values": raw_negative, "raw_min_radiance": raw_min, "frames_with_negative_values": frames_negative,
                          "clamped_to_zero": True,
                          "note": "the remodulated radiance (exp(out) - 1) * albedo can dip below zero in dark regions; the linear output "
                                  "(denoised_XXXX.exr) is clamped to >= 0.0, the figures here are the raw network output (PNGs and metrics are "
                                  "unaffected: the display transform clamps at 0)"},
        "exposure": {"mode": "auto" if args.exposure == "auto" else "manual", "value": float(expo.flatten()[0]), "locked_on_frame": expo_frame,
                     "deferred_frames": late, "lit_luminance_threshold": LIT_LUMINANCE if args.exposure == "auto" else None,
                     "note": "applies to denoised_XXXX.png and compare_XXXX.png; the metrics use the reference's own exposure. 'auto' locks "
                             "on the first frame whose input mean luminance (pixels capped at 1.0) exceeds the threshold; the PNGs of the "
                             "frames before it are written afterwards with the same exposure; 1.0 when every frame is black"},
        "outputs": {"files_written": written, "compare_animation": compare,
                    "formats": {"exr": "float32 RGB, ZIP, linear radiance clamped to >= 0", "png": "ACES filmic + sRGB, 8 bit"}},
        "metrics": metrics, "notes": notes,
        "software": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                     "onnxruntime": __import__("onnxruntime").__version__},
    }
    _atomic_json(out / "report.json", report)
    el = report["timing_ms"]["engine_total_per_frame"]
    log(f"done: {info.n} frame(s) in {report['timing_ms']['run_seconds']:.1f} s | engine {el['mean']:.1f} ms mean / {el['median']:.1f} median / "
        f"{el['p95']:.1f} p95 per frame | NaN/Inf written: {written_nonfinite} (input values replaced: {sum(replaced.values())}, network pixels "
        f"replaced: {stab['nonfinite_network_pixels']}) | largest radiance written: {max_written:.4g}" +
        (f" | negative radiance clamped to 0: {raw_negative} value(s), min {raw_min:.3f}" if raw_negative else "") +
        f" | status: {status} | report: {out / 'report.json'}")
    if metrics:
        flagged = stab["extreme_frames"]
        log(f"metrics vs {metrics['frames_scored']} reference frame(s): PSNR {metrics['noisy']['psnr']:.2f} -> {metrics['denoised']['psnr']:.2f} dB, "
            f"SSIM {metrics['noisy']['ssim']:.3f} -> {metrics['denoised']['ssim']:.3f}" +
            (f" | FLAGGED frame(s) {flagged[:RESET_LOG_MAX]}: extreme values were limited for the score" if flagged else ""))
    for n in notes:
        if n not in announced:
            log(f"note: {n}")
    for w in warnings:
        log(f"WARNING: {w}")
    return report


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except InputError as exc:
        sys.exit(f"denoise_seq: error: {exc}")


if __name__ == "__main__":
    main()
