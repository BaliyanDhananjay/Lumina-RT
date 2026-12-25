"""LuminaRT sequence dataset: EXR loading, albedo demodulation, view-space normals, synchronized augmentation.

One item is a whole 8-frame sequence (all tensors float32, S = crop size for training, 512 for validation):

    noisy_a, noisy_b [T, 3, S, S]  log1p(max(C / (A_safe + eps), 0)) of the seedA / seedB 1-SPP renders
    albedo           [T, 3, S, S]  DiffCol + GlossCol (raw; 0 on sky and pure black)
    guard            [T, 3, S, S]  1.0 where albedo < 1e-2 (A_safe = 1.0 there); reused by `remodulate`
    normal           [T, 3, S, S]  unit VIEW-space normal in the image frame: +X right, +Y down, +Z towards the
                                   camera (-Z into the scene); zeros on sky
    depth            [T, 1, S, S]  clamp(Z, 0, 30) / 30, so sky (1e10) -> 1.0
    flow             [T, 2, S, S]  image-frame displacement to the previous frame in pixels, (prev_dx, -prev_dy);
                                   flow[0] is not used (no frame -1)
    ref              [3, S, S]     validation only: 512-SPP linear radiance of frame 0
    refs             [T, 3, S, S]  validation only: 512-SPP linear radiance of every frame (zeros where none exists)
    ref_valid        [T] bool      validation only: which frames of `refs` hold a reference (frame 0 always does)

Normals are stored world-space in the EXRs; `meta.json` holds one world->camera rotation per frame
(data_gen/add_camera_meta.py) which is applied here. Flips / rotations act on the image AND on the vector channels
(normal xy, flow xy) so geometry stays consistent: hflip negates x, vflip negates y, one clockwise 90-degree turn maps
(vx, vy) -> (-vy, vx) (+Y is down, so that is the clockwise direction).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(ROOT / "data_gen"))
sys.path.insert(0, str(SRC))
from verify_exr import ALBEDO_GUARD, DEPTH_FAR, load_exr, load_noisy  # noqa: E402
from warping import blender_vector_to_flow  # noqa: E402

CAM_TO_IMAGE = np.diag([1.0, -1.0, 1.0])  # Blender camera space (+Y up) -> image frame (+Y down)
VECTOR_KEYS = ("normal", "flow")          # carry an (x, y) pair in channels 0, 1
IMAGE_KEYS = ("noisy_a", "noisy_b", "albedo", "guard", "normal", "depth", "flow", "ref", "refs")


# --------------------------------------------------------------------------- #
# demodulation / remodulation
# --------------------------------------------------------------------------- #
def log_demod(noisy, albedo, eps):
    """Linear radiance + albedo [..., 3, H, W] -> (log1p(max(C / (A_safe + eps), 0)), guard mask as float)."""
    guard = albedo < ALBEDO_GUARD
    safe = torch.where(guard, torch.ones_like(albedo), albedo)
    return torch.log1p((noisy / (safe + eps)).clamp(min=0.0)), guard.to(noisy.dtype)


def remodulate(log_irr, albedo, guard, eps):
    """Exact inverse of `log_demod` (same guard mask): C = (exp(I) - 1) * (A_safe + eps)."""
    safe = torch.where(guard > 0.5, torch.ones_like(albedo), albedo)
    return torch.expm1(log_irr) * (safe + eps)


def world_to_image_normal(normal, world_to_view):
    """[H, W, 3] world-space normals -> image-frame view-space normals (+X right, +Y down, +Z towards camera)."""
    m = CAM_TO_IMAGE @ np.asarray(world_to_view, dtype=np.float64)
    return (normal @ m.T).astype(np.float32)


# --------------------------------------------------------------------------- #
# augmentation (image + vector channels together)
# --------------------------------------------------------------------------- #
def _turn_vector(v, hflip, vflip, rot):
    """Apply the flips and `rot` clockwise quarter turns to the (x, y) pair in channels 0, 1 of v."""
    x, y = v[..., 0, :, :], v[..., 1, :, :]
    if hflip:
        x = -x
    if vflip:
        y = -y
    for _ in range(rot % 4):
        x, y = -y, x
    return torch.cat([torch.stack((x, y), dim=-3), v[..., 2:, :, :]], dim=-3)


def transform(sample, top=0, left=0, size=None, hflip=False, vflip=False, rot=0):
    """Crop (size x size at top/left; None = no crop), flip, rotate clockwise `rot` quarter turns - in that order."""
    out = {}
    for k, v in sample.items():
        if k not in IMAGE_KEYS:
            out[k] = v
            continue
        if size is not None:
            v = v[..., top:top + size, left:left + size]
        if hflip:
            v = v.flip(-1)
        if vflip:
            v = v.flip(-2)
        if rot % 4:
            v = torch.rot90(v, -(rot % 4), dims=(-2, -1))  # negative k = clockwise
        if k in VECTOR_KEYS:
            v = _turn_vector(v, hflip, vflip, rot)
        out[k] = v.contiguous()
    return out


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class LuminaDataset(Dataset):
    """Sequences under <dataset_dir>/<split>/seq_XXXX. Train: random crop + flips/rotations; val: full frames."""

    def __init__(self, split="train", root=None, cfg=None, crop=None, augment=None):
        cfg = cfg or yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]
        self.eps, self.seq_len = cfg["epsilon"], cfg["frames_per_sequence"]
        train = split == "train"
        self.crop = (cfg["crop_size"] if train else None) if crop is None else (crop or None)
        self.augment = train if augment is None else augment
        self.with_ref = split == "val"
        self.dirs = sorted((Path(root) if root else ROOT / cfg["dataset_dir"]).joinpath(split).glob("seq_*"))
        if not self.dirs:
            raise FileNotFoundError(f"no sequences under {split!r} in {root or ROOT / cfg['dataset_dir']}")

    def __len__(self):
        return len(self.dirs)

    def load(self, i):
        """Full-resolution, un-augmented sequence i."""
        d = self.dirs[i]
        meta = json.loads((d / "meta.json").read_text())
        if "camera_world_to_view" not in meta:
            raise KeyError(f"{d / 'meta.json'} has no camera_world_to_view; run data_gen/add_camera_meta.py")
        chw = lambda x: torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        cols = {k: [] for k in ("noisy_a", "noisy_b", "albedo", "guard", "normal", "depth", "flow")}
        for t in range(self.seq_len):
            a = load_exr(d / f"frame_{t:04d}_seedA.exr")
            b = load_noisy(d / f"frame_{t:04d}_seedB.exr")  # G-buffers are identical across seeds: only seed B's radiance is read
            albedo = chw(a["albedo"])
            noisy_a, guard = log_demod(chw(a["noisy"]), albedo, self.eps)
            noisy_b, _ = log_demod(chw(b), albedo, self.eps)
            cols["noisy_a"].append(noisy_a)
            cols["noisy_b"].append(noisy_b)
            cols["albedo"].append(albedo)
            cols["guard"].append(guard)
            cols["normal"].append(chw(world_to_image_normal(a["normal"], meta["camera_world_to_view"][t])))
            cols["depth"].append(chw(np.clip(a["depth"], 0.0, DEPTH_FAR) / DEPTH_FAR))
            cols["flow"].append(blender_vector_to_flow(chw(a["vector"])))
        sample = {k: torch.stack(v) for k, v in cols.items()}
        if self.with_ref:
            refs, valid = [], []
            for t in range(self.seq_len):
                path = d / f"frame_{t:04d}_ref.exr"
                valid.append(path.exists())
                refs.append(chw(load_noisy(path)) if valid[-1] else torch.zeros_like(sample["albedo"][0]))
            if not valid[0]:
                raise FileNotFoundError(f"{d / 'frame_0000_ref.exr'} is missing")
            sample["refs"], sample["ref_valid"] = torch.stack(refs), torch.tensor(valid)
            sample["ref"] = sample["refs"][0]
        sample["name"] = d.name
        return sample

    def __getitem__(self, i):
        sample = self.load(i)
        h, w = sample["depth"].shape[-2:]
        top = left = 0
        if self.crop:
            top = int(torch.randint(0, h - self.crop + 1, ()))
            left = int(torch.randint(0, w - self.crop + 1, ()))
        flips = (bool(torch.rand(()) < 0.5), bool(torch.rand(()) < 0.5), int(torch.randint(0, 4, ()))) if self.augment else (False, False, 0)
        return transform(sample, top, left, self.crop, *flips)
