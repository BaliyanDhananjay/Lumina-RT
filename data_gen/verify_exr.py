"""LuminaRT EXR sanity checker & diagnostic visualizer.

Loads a LuminaRT multilayer EXR (and its seedA/seedB sibling if present), prints every
pass / channel it finds, verifies finite values, G-buffer consistency, albedo demodulation
(with the sky/black albedo guard) and motion-vector statistics, then saves a diagnostic
PNG grid:

    row 1: [Noisy | Albedo | Normals | Depth | Motion]
    row 2: [Noisy (other seed) | Demodulated log1p | Environment | Diffuse Color | Glossy Color]

`load_exr()` / `demodulate()` are importable by src/dataset.py.

Usage:
    python data_gen/verify_exr.py dataset_test/frame_0000_seedA.exr [--out diagnostic.png]
Exit code 0 = all checks passed.
"""
import argparse
import os
import re
import sys

import numpy as np

import Imath  # ships with the OpenEXR wheel
import OpenEXR

ALBEDO_GUARD = 1e-2   # albedo below this (sky / pure black) falls back to 1.0 before dividing
EPSILON = 1e-3
DEPTH_FAR = 30.0      # camera clip_end used by generate_scenes.py


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _strip_layer(name):
    """'ViewLayer.Normal.X' -> 'Normal.X', 'ViewLayer.Diffuse Color' -> 'Diffuse Color'."""
    return name.split(".", 1)[1] if "." in name else name


def load_exr_channels(path):
    """Return {short_channel_name: ndarray} for every channel of every part."""
    out = {}
    with_parts = OpenEXR.File(str(path))
    for part in with_parts.parts:
        for name, ch in part.channels.items():
            out[_strip_layer(name)] = np.asarray(ch.pixels)
    return out


# the per-channel names (layer prefix stripped) that load_exr() needs; a test checks that load_exr rejects each of them when it is missing
REQUIRED_CHANNELS = ("Combined.R", "Combined.G", "Combined.B", "Depth.Z", "Normal.X", "Normal.Y", "Normal.Z",
                     "Vector.X", "Vector.Y", "Vector.Z", "Vector.W", "Diffuse Color.R", "Diffuse Color.G", "Diffuse Color.B",
                     "Glossy Color.R", "Glossy Color.G", "Glossy Color.B")


def inspect_exr(path):
    """(width, height, {short channel names}) of an EXR from its headers alone (no pixel is decoded, ~1 ms per file).

    Raises ValueError when the parts disagree on the data window or the file cannot be read as OpenEXR."""
    try:
        parts = OpenEXR.File(str(path), header_only=True).parts
    except Exception as exc:  # not an EXR, truncated, unreadable
        raise ValueError(f"{os.path.basename(str(path))} cannot be read as an OpenEXR file ({exc})") from exc
    names, sizes = set(), set()
    for part in parts:
        names.update(_strip_layer(ch.name) for ch in part.header["channels"])
        lo, hi = part.header["dataWindow"]
        sizes.add((int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)))
    if len(sizes) != 1:
        raise ValueError(f"{os.path.basename(str(path))}: its parts have different sizes {sorted(sizes)}")
    width, height = sizes.pop()
    return width, height, names


def load_exr(path):
    """Load a LuminaRT EXR into float32 arrays of shape (H, W, C).

    Keys: noisy(3) albedo(3) diffcol(3) glosscol(3) normal(3) depth(1) vector(4) env(3)
    albedo = DiffCol + GlossCol (blueprint section 6.2).  vector = Blender (prev_dx, prev_dy, next_dx, next_dy)
    in bottom-up pixel coordinates; it is returned untouched (see src/warping.py for the convention fix).
    """
    ch = load_exr_channels(path)

    def need(*names):
        missing = [n for n in names if n not in ch]
        if missing:
            raise KeyError(f"{os.path.basename(path)} is missing channel(s) {missing}; found {sorted(ch)}")

    need("Combined", "Depth.Z", "Normal.X", "Normal.Y", "Normal.Z", "Vector.X", "Vector.Y", "Vector.Z",
         "Vector.W", "Diffuse Color", "Glossy Color")
    d = {
        "noisy": ch["Combined"][..., :3],
        "diffcol": ch["Diffuse Color"][..., :3],
        "glosscol": ch["Glossy Color"][..., :3],
        "normal": np.stack([ch["Normal.X"], ch["Normal.Y"], ch["Normal.Z"]], -1),
        "depth": ch["Depth.Z"][..., None],
        "vector": np.stack([ch["Vector.X"], ch["Vector.Y"], ch["Vector.Z"], ch["Vector.W"]], -1),
    }
    d["albedo"] = d["diffcol"] + d["glosscol"]
    if "Environment" in ch:
        d["env"] = ch["Environment"][..., :3]
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}


def load_noisy(path):
    """Only the Combined pass of a LuminaRT EXR -> float32 (H, W, 3), bit-identical to load_exr(path)["noisy"].

    The renders are multi-part files whose first part is ViewLayer.Combined; the classic InputFile API reads just that part and
    skips decoding the six other passes (~4x faster), which is all the second noise seed and the references need. Falls back to
    load_exr when the first part holds no Combined RGB.
    """
    f = OpenEXR.InputFile(str(path))
    try:
        header = f.header()
        rgb = {}
        for name in header["channels"]:
            layer, _, comp = name.rpartition(".")
            if layer.rsplit(".", 1)[-1] == "Combined" and comp in ("R", "G", "B"):
                rgb[comp] = name
        if len(rgb) != 3:
            return load_exr(path)["noisy"]
        dw = header["dataWindow"]
        w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        raw = f.channels([rgb["R"], rgb["G"], rgb["B"]], Imath.PixelType(Imath.PixelType.FLOAT))
    finally:
        f.close()
    return np.stack([np.frombuffer(c, dtype=np.float32).reshape(h, w) for c in raw], axis=-1)


def demodulate(noisy, albedo, eps=EPSILON):
    """I_demod = C / (A + eps), with albedo < ALBEDO_GUARD replaced by 1.0 (no 1000x noise amplification)."""
    safe = np.where(albedo < ALBEDO_GUARD, 1.0, albedo)
    return noisy / (safe + eps)


def normalize_depth(depth):
    return np.clip(depth / DEPTH_FAR, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# visualisation
# --------------------------------------------------------------------------- #
def _to_srgb(x):
    x = np.clip(x, 0, None)
    x = x / (1.0 + x)                      # Reinhard
    return np.clip(x ** (1 / 2.2), 0, 1)   # display gamma


def _flow_rgb(v):
    """prev-frame motion (dx, dy) -> colour; neutral grey = no motion."""
    mag = np.percentile(np.abs(v[..., :2]), 99) + 1e-6
    return np.clip(np.concatenate([0.5 + 0.5 * v[..., :2] / mag, np.full_like(v[..., :1], 0.5)], -1), 0, 1)


def save_grid(a, b, path):
    from PIL import Image

    dep = normalize_depth(a["depth"])
    demod = demodulate(a["noisy"], a["albedo"])
    env = a.get("env", np.zeros_like(a["noisy"]))
    row1 = [_to_srgb(a["noisy"]), _to_srgb(a["albedo"]), a["normal"] * 0.5 + 0.5, np.repeat(dep, 3, -1),
            _flow_rgb(a["vector"])]
    row2 = [_to_srgb(b["noisy"] if b is not None else a["noisy"]), np.clip(np.log1p(demod) / 2.0, 0, 1),
            _to_srgb(env), _to_srgb(a["diffcol"]), _to_srgb(a["glosscol"])]
    grid = np.concatenate([np.concatenate(r, 1) for r in (row1, row2)], 0)
    Image.fromarray((np.clip(grid, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self):
        self.failed = 0

    def check(self, ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        self.failed += 0 if ok else 1


def sibling(path):
    m = re.search(r"seed([AB])\.exr$", path)
    if not m:
        return None
    other = path[:m.start(1)] + ("B" if m.group(1) == "A" else "A") + ".exr"
    return other if os.path.exists(other) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exr")
    ap.add_argument("--out", default=None, help="diagnostic PNG path (default: <exr>.diagnostic.png)")
    args = ap.parse_args()
    rep = Report()

    print(f"== {args.exr}")
    ch = load_exr_channels(args.exr)
    print("EXR channels (layer prefix stripped):")
    for k in sorted(ch):
        print(f"  {k:<18} shape={ch[k].shape} dtype={ch[k].dtype}")

    a = load_exr(args.exr)
    H, W = a["noisy"].shape[:2]
    print(f"resolution {W}x{H}")

    print("finite values:")
    for k, v in a.items():
        rep.check(bool(np.isfinite(v).all()), f"{k:<8} finite (min={v.min():.4g}, max={v.max():.4g}, mean={v.mean():.4g})")

    print("depth / normals:")
    bg = a["depth"][..., 0] > DEPTH_FAR
    geo = ~bg
    rep.check(geo.mean() > 0.2, f"geometry coverage {geo.mean() * 100:.1f}% (background/sky {bg.mean() * 100:.1f}%)")
    nlen = np.linalg.norm(a["normal"], axis=-1)
    unit = np.abs(nlen[geo] - 1.0) < 0.05
    rep.check(unit.mean() > 0.97, f"normals unit length on geometry: {unit.mean() * 100:.2f}% (range of |n|: {nlen[geo].min():.3f}..{nlen[geo].max():.3f})")
    print(f"  depth on geometry: {a['depth'][geo].min():.3f}..{a['depth'][geo].max():.3f} m  (normalised by {DEPTH_FAR:g})")

    print("albedo demodulation:")
    alb_lum = a["albedo"].mean(-1)
    guard = alb_lum < ALBEDO_GUARD
    rep.check(a["albedo"].min() >= 0, f"albedo >= 0, max {a['albedo'].max():.3f}")
    print(f"  pixels using albedo guard (<{ALBEDO_GUARD}): {guard.mean() * 100:.2f}%")
    demod = demodulate(a["noisy"], a["albedo"])
    rep.check(bool(np.isfinite(demod).all()), f"demodulated radiance finite (max {demod.max():.3g})")
    print(f"  fireflies (demod > 50): {(demod.max(-1) > 50).sum()} px;  log1p range {np.log1p(np.clip(demod, 0, None)).min():.3f}..{np.log1p(np.clip(demod, 0, None)).max():.3f}")
    rep.check(np.isfinite(np.log1p(np.clip(demod, 0, None))).all(), "log1p(max(demod,0)) finite")

    print("motion vectors (Blender prev_dx, prev_dy, next_dx, next_dy; pixels, y bottom-up):")
    v = a["vector"]
    nz = (np.abs(v[..., :2]).max(-1) > 1e-6)
    for i, n in enumerate(("prev_dx", "prev_dy", "next_dx", "next_dy")):
        print(f"  {n:<8} min={v[..., i].min():8.3f} max={v[..., i].max():8.3f} mean={v[..., i].mean():8.3f}")
    rep.check(bool(nz.any()), f"non-zero motion on {nz.mean() * 100:.1f}% of pixels (camera/object are animated)")
    rep.check(np.abs(v).max() < max(H, W), f"|motion| < image size (max {np.abs(v).max():.2f} px)")

    other = sibling(args.exr)
    b = None
    if other:
        print(f"Noise2Noise pair check vs {os.path.basename(other)}:")
        b = load_exr(other)
        for k in ("albedo", "normal", "depth", "vector"):
            diff = np.abs(a[k] - b[k]).max()
            rep.check(diff < 1e-3, f"{k:<7} identical across seeds (max |A-B| = {diff:.2e})")
        diff = np.abs(a["noisy"] - b["noisy"]).mean()
        rep.check(diff > 1e-4, f"noisy differs across seeds (mean |A-B| = {diff:.4f})  -> independent noise")
        ma, mb = a["noisy"].mean(), b["noisy"].mean()
        rep.check(abs(ma - mb) / max(ma, 1e-6) < 0.15, f"mean radiance agrees (A={ma:.4f}, B={mb:.4f}) -> same expectation")

    out = args.out or os.path.splitext(args.exr)[0] + ".diagnostic.png"
    save_grid(a, b, out)
    print(f"diagnostic grid saved: {os.path.abspath(out)}")
    print(f"RESULT: {'ALL CHECKS PASSED' if rep.failed == 0 else str(rep.failed) + ' CHECK(S) FAILED'}")
    sys.exit(0 if rep.failed == 0 else 1)


if __name__ == "__main__":
    main()
