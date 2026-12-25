"""LuminaRT dataset sanity check.

Walks <dataset_dir>/{train,val}/seq_XXXX and verifies:
  * the number of sequences per split matches configs/default.yaml, and every meta.json has the configured frame count
    and resolution, its scene seed (train: index, val: 1000 + index) and one valid world->camera rotation per frame
  * every sequence has all frame_XXXX_seed{A,B}.exr (+ frame_0000_ref.exr for val, and the other frames' references
    listed in meta.json `reference_frames`, see add_val_references.py) and no files left by an interrupted render
    (*_partial.exr, *.tmp)
  * every EXR loads, has all required channels and only finite values
  * Noise2Noise invariants per frame: albedo / normal / depth / vector identical across seedA and seedB,
    noisy differs
  * validation references: mean radiance agrees with the 1-SPP frame and the depth pass is identical to it
    (the reference belongs to that frame)
Prints file count, total size on disk, how many validation frames have a 512-SPP reference and a PASS/FAIL summary.
Exit code 0 = all good.

Usage: RT\\Scripts\\python.exe data_gen\\check_dataset.py [--dataset dataset] [--config configs/default.yaml] [--workers 6]
"""
import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_dataset import VAL_SEED_OFFSET  # noqa: E402
from verify_exr import load_exr  # noqa: E402

STATIC = ("albedo", "normal", "depth", "vector")


def _where(path):
    """'val/seq_0003/frame_0002_seedA.exr' (train and val sequences share their names)."""
    return f"{path.parent.parent.name}/{path.parent.name}/{path.name}"


def check_meta(meta, seq_len, seed=None, resolution=None):
    """Problem strings for one meta.json: frame count, scene seed, resolution and the per-frame world->camera rotations."""
    problems = []
    if meta.get("frames_rendered") != seq_len:
        problems.append(f"meta frames_rendered != {seq_len}")
    if seed is not None and meta.get("seed") != seed:
        problems.append(f"meta seed {meta.get('seed')} != {seed}")
    if resolution is not None and meta.get("resolution") != resolution:
        problems.append(f"meta resolution {meta.get('resolution')} != {resolution}")
    rot = np.array(meta.get("camera_world_to_view", []), dtype=np.float64)
    if rot.shape != (seq_len, 3, 3):
        problems.append(f"meta camera_world_to_view has shape {rot.shape}, expected {(seq_len, 3, 3)}")
    elif not (np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-6) and np.allclose(np.linalg.det(rot), 1, atol=1e-6)):
        problems.append("meta camera_world_to_view is not a rotation (orthonormal, det +1)")
    return problems


def check_frame(args):
    """Return a list of problem strings for one (A, B[, ref]) frame group."""
    a_path, b_path, ref_path = args
    problems = []
    try:
        a, b = load_exr(a_path), load_exr(b_path)
    except Exception as exc:  # unreadable / missing channels
        return [f"{_where(a_path)}: load failed: {exc}"]
    for name, d in (("A", a), ("B", b)):
        bad = [k for k, v in d.items() if not np.isfinite(v).all()]
        if bad:
            problems.append(f"{_where(a_path)}: non-finite in seed{name}: {bad}")
    for k in STATIC:
        if np.abs(a[k] - b[k]).max() > 1e-3:
            problems.append(f"{_where(a_path)}: {k} differs across seeds")
    if np.abs(a["noisy"] - b["noisy"]).mean() < 1e-4:
        problems.append(f"{_where(a_path)}: seedA and seedB noise identical")
    if ref_path is not None:
        try:
            r = load_exr(ref_path)
            if not all(np.isfinite(v).all() for v in r.values()):
                problems.append(f"{_where(ref_path)}: non-finite values")
            ma, mr = a["noisy"].mean(), r["noisy"].mean()
            if abs(ma - mr) / max(mr, 1e-6) > 0.25:
                problems.append(f"{_where(ref_path)}: mean radiance {mr:.3f} vs 1-SPP {ma:.3f}")
            if np.abs(r["depth"] - a["depth"]).max() > 1e-3:  # Depth is not anti-aliased, so any pose mismatch shows up
                problems.append(f"{_where(ref_path)}: depth differs from the 1-SPP frame (misaligned reference)")
        except Exception as exc:
            problems.append(f"{_where(ref_path)}: load failed: {exc}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="default: data.dataset_dir of --config")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--seq-len", type=int, default=None, help="default: data.frames_per_sequence of --config")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)["data"]
    root = Path(args.dataset) if args.dataset else ROOT / cfg["dataset_dir"]
    seq_len = args.seq_len or cfg["frames_per_sequence"]
    resolution = cfg["render_resolution"][0]
    expected = {"train": cfg["num_train_sequences"], "val": cfg["num_val_sequences"]}

    problems, groups = [], []
    counts = {"train": 0, "val": 0}
    refs_present = refs_total = 0
    if not root.is_dir():
        problems.append(f"{root} is not a directory")
    for split, with_ref, seed_offset in (("train", False, 0), ("val", True, VAL_SEED_OFFSET)):
        for seq in sorted((root / split).glob("seq_*")):
            counts[split] += 1
            where = f"{split}/{seq.name}"
            leftovers = sorted(p.name for p in seq.iterdir() if p.name.endswith(("_partial.exr", ".tmp")))
            if leftovers:
                problems.append(f"{where}: files left by an interrupted run: {leftovers}")
            ref_frames = {0}  # frame 0 always has a reference; data_gen/add_val_references.py adds the other frames
            index = re.fullmatch(r"seq_(\d+)", seq.name)
            try:
                meta_json = json.loads((seq / "meta.json").read_text())
            except FileNotFoundError:
                problems.append(f"{where}: meta.json missing")
            except (ValueError, OSError) as exc:
                problems.append(f"{where}: meta.json unreadable ({exc})")
            else:
                seed = seed_offset + int(index.group(1)) if index else None
                problems.extend(f"{where}: {p}" for p in check_meta(meta_json, seq_len, seed, resolution))
                ref_frames |= set(meta_json.get("reference_frames", []))
            for t in range(seq_len):
                a, b = seq / f"frame_{t:04d}_seedA.exr", seq / f"frame_{t:04d}_seedB.exr"
                if not (a.exists() and b.exists()):
                    problems.append(f"{where}: frame {t} missing seedA/seedB")
                    continue
                ref = seq / f"frame_{t:04d}_ref.exr" if with_ref else None
                if ref is not None:
                    refs_total += 1
                    if ref.exists():
                        refs_present += 1
                    else:
                        if t in ref_frames:
                            problems.append(f"{where}: reference for frame {t} missing")
                        ref = None
                groups.append((a, b, ref))
        if counts[split] != expected[split]:
            problems.append(f"{split}: {counts[split]} sequences found, {Path(args.config).name} expects {expected[split]}")

    print(f"sequences: train={counts['train']} val={counts['val']}; checking {len(groups)} frame pairs with {args.workers} workers ...")
    if groups:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(check_frame, groups, chunksize=8):
                problems.extend(res)

    exrs = list(root.rglob("*.exr"))
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    n_ref = sum(1 for p in exrs if p.name.endswith("_ref.exr"))
    print(f"files: {len(exrs)} EXR ({len(exrs) - n_ref} noisy + {n_ref} reference), "
          f"{len(list(root.rglob('meta.json')))} meta.json | size on disk: {total / 1e9:.2f} GB")
    print(f"validation frames with a 512-SPP reference: {refs_present} of {refs_total}")
    print(f"problems: {len(problems)}")
    for p in problems[:40]:
        print("  -", p)
    print("RESULT:", "ALL CHECKS PASSED" if not problems else "FAILED")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
