"""LuminaRT dataset sanity check.

Walks <dataset_dir>/{train,val}/seq_XXXX and verifies:
  * every sequence has all frame_XXXX_seed{A,B}.exr (+ frame_0000_ref.exr for val, and the other frames' references
    listed in meta.json `reference_frames`, see add_val_references.py) and a meta.json whose
    camera_world_to_view holds one valid rotation matrix per frame
  * every EXR loads, has all required channels and only finite values
  * Noise2Noise invariants per frame: albedo / normal / depth / vector identical across seedA and seedB,
    noisy differs
  * validation references: mean radiance agrees with the 1-SPP frame and the depth pass is identical to it
    (the reference belongs to that frame)
Prints file count, total size on disk and a PASS/FAIL summary. Exit code 0 = all good.

Usage: RT\\Scripts\\python.exe data_gen\\check_dataset.py [--dataset dataset] [--workers 6]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_exr import load_exr  # noqa: E402

STATIC = ("albedo", "normal", "depth", "vector")


def check_meta(meta, seq_len):
    """Problem strings for one meta.json: frame count and the per-frame world->camera rotations."""
    problems = []
    if meta.get("frames_rendered") != seq_len:
        problems.append(f"meta frames_rendered != {seq_len}")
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
        return [f"{a_path.parent.name}/{a_path.name}: load failed: {exc}"]
    for name, d in (("A", a), ("B", b)):
        bad = [k for k, v in d.items() if not np.isfinite(v).all()]
        if bad:
            problems.append(f"{a_path.parent.name}/{a_path.stem}: non-finite in seed{name}: {bad}")
    for k in STATIC:
        if np.abs(a[k] - b[k]).max() > 1e-3:
            problems.append(f"{a_path.parent.name}/{a_path.stem}: {k} differs across seeds")
    if np.abs(a["noisy"] - b["noisy"]).mean() < 1e-4:
        problems.append(f"{a_path.parent.name}/{a_path.stem}: seedA and seedB noise identical")
    if ref_path is not None:
        try:
            r = load_exr(ref_path)
            if not all(np.isfinite(v).all() for v in r.values()):
                problems.append(f"{ref_path.parent.name}/{ref_path.name}: non-finite values")
            ma, mr = a["noisy"].mean(), r["noisy"].mean()
            if abs(ma - mr) / max(mr, 1e-6) > 0.25:
                problems.append(f"{ref_path.parent.name}/{ref_path.name}: mean radiance {mr:.3f} vs 1-SPP {ma:.3f}")
            if np.abs(r["depth"] - a["depth"]).max() > 1e-3:  # Depth is not anti-aliased, so any pose mismatch shows up
                problems.append(f"{ref_path.parent.name}/{ref_path.name}: depth differs from the 1-SPP frame (misaligned reference)")
        except Exception as exc:
            problems.append(f"{ref_path.parent.name}/{ref_path.name}: load failed: {exc}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(Path(__file__).resolve().parent.parent / "dataset"))
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    root = Path(args.dataset)

    problems, groups = [], []
    counts = {"train": 0, "val": 0}
    for split, with_ref in (("train", False), ("val", True)):
        for seq in sorted((root / split).glob("seq_*")):
            counts[split] += 1
            meta = seq / "meta.json"
            ref_frames = {0}  # frame 0 always has a reference; data_gen/add_val_references.py adds the other frames
            if not meta.exists():
                problems.append(f"{split}/{seq.name}: meta.json missing")
            else:
                meta_json = json.loads(meta.read_text())
                problems.extend(f"{split}/{seq.name}: {p}" for p in check_meta(meta_json, args.seq_len))
                ref_frames |= set(meta_json.get("reference_frames", []))
            for t in range(args.seq_len):
                a, b = seq / f"frame_{t:04d}_seedA.exr", seq / f"frame_{t:04d}_seedB.exr"
                if not (a.exists() and b.exists()):
                    problems.append(f"{split}/{seq.name}: frame {t} missing seedA/seedB")
                    continue
                ref = seq / f"frame_{t:04d}_ref.exr" if with_ref else None
                if ref is not None and not ref.exists():
                    if t in ref_frames:
                        problems.append(f"{split}/{seq.name}: reference for frame {t} missing")
                    ref = None
                groups.append((a, b, ref))

    print(f"sequences: train={counts['train']} val={counts['val']}; checking {len(groups)} frame pairs with {args.workers} workers ...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(check_frame, groups, chunksize=8):
            problems.extend(res)

    exrs = list(root.rglob("*.exr"))
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    n_ref = sum(1 for p in exrs if p.name.endswith("_ref.exr"))
    print(f"files: {len(exrs)} EXR ({len(exrs) - n_ref} noisy + {n_ref} reference), "
          f"{len(list(root.rglob('meta.json')))} meta.json | size on disk: {total / 1e9:.2f} GB")
    print(f"problems: {len(problems)}")
    for p in problems[:40]:
        print("  -", p)
    print("RESULT:", "ALL CHECKS PASSED" if not problems else "FAILED")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
