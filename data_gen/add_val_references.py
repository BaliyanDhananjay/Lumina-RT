"""Back-fill 512-SPP references for frames 1..7 of the validation sequences (frame 0 already has one).

The blueprint renders a single reference per validation scene (frame_0000_ref.exr). A recurrent denoiser has no history
at frame 0, so its temporal path - and the gap between spatial-only and full denoising - can only be scored on later
frames. This adds frame_0001_ref.exr ... frame_0007_ref.exr; nothing existing is touched or re-rendered.

Every scene is rebuilt from its seed exactly as in add_camera_meta.py and only used if it reproduces the identity fields
and the per-frame camera rotations stored in meta.json, so a reference can never belong to a different scene or frame.
render_to() skips files that already exist, so an interrupted run simply resumes. The reference seed is 0 for every
frame (as for frame 0); for t >= 1 it differs from the 1-SPP seeds 2t and 2t + 1, so a reference never shares samples
with the noisy frame it scores.

Usage:
    blender --background --factory-startup --python-exit-code 1 --python data_gen/add_val_references.py -- --dataset dataset [--spp 512] [--limit N]
"""
import argparse
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_scenes  # noqa: E402
import render_sequence  # noqa: E402

IDENTITY_KEYS = ("seed", "seq_len", "resolution", "window", "sky_strength", "mover_kind", "mover")


def same_rotations(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) <= tol for ra, rb in zip(a, b) for r, s in zip(ra, rb) for x, y in zip(r, s))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only the first N validation sequences")
    args = ap.parse_args(argv)
    val = os.path.join(os.path.abspath(args.dataset), "val")

    rendered = complete = 0
    mismatches = []
    for name in sorted(d for d in os.listdir(val) if d.startswith("seq_"))[:args.limit]:
        seq = os.path.join(val, name)
        meta_path = os.path.join(seq, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        n = meta["seq_len"]
        refs = [os.path.join(seq, f"frame_{t:04d}_ref.exr") for t in range(n)]
        todo = [t for t in range(n) if not os.path.exists(refs[t])]
        if not todo and meta.get("reference_frames") == list(range(n)):
            complete += 1
            continue
        if todo:
            new = generate_scenes.build_scene(meta["seed"], n, meta["resolution"])
            if any(new[k] != meta[k] for k in IDENTITY_KEYS) or not same_rotations(new["camera_world_to_view"], meta["camera_world_to_view"]):
                mismatches.append(name)
                continue
            render_sequence.configure_render(meta["resolution"])
            render_sequence.enable_gpu()
            scene = bpy.context.scene
            for t in todo:
                scene.frame_set(t + 1)  # Blender frames are 1-based; file index t is 0-based
                render_sequence.render_to(refs[t], 0, args.spp)
            rendered += len(todo)
        meta["reference_frames"] = [t for t in range(n) if os.path.exists(refs[t])]
        meta["reference_spp"] = args.spp
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, meta_path)
        print(f"[add_val_references] {name}: references for frames {meta['reference_frames']}")
    print(f"[add_val_references] rendered {rendered} references, {complete} sequences already complete, "
          f"scene mismatches {len(mismatches)} {mismatches}")
    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
