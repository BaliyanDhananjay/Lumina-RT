"""Back-fill per-frame camera rotations into the meta.json of an already rendered dataset (no rendering).

Every scene is rebuilt deterministically from its seed with generate_scenes.build_scene (which now records
`camera_world_to_view`). A sequence is only updated if the rebuilt scene reproduces the identity fields already in its
meta.json, so a matrix can never be attached to the wrong scene. Writes are atomic and the pass is idempotent.

Usage:
    blender --background --factory-startup --python-exit-code 1 --python data_gen/add_camera_meta.py -- --dataset dataset [--limit N]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_scenes  # noqa: E402

IDENTITY_KEYS = ("seed", "seq_len", "resolution", "window", "sky_strength", "mover_kind", "mover")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N sequences of each split")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.dataset)

    updated = skipped = 0
    mismatches = []
    for split in ("train", "val"):
        seqs = sorted(d for d in os.listdir(os.path.join(root, split)) if d.startswith("seq_"))
        for name in seqs[:args.limit]:
            path = os.path.join(root, split, name, "meta.json")
            with open(path) as f:
                meta = json.load(f)
            new = generate_scenes.build_scene(meta["seed"], meta["seq_len"], meta["resolution"])
            if any(new[k] != meta[k] for k in IDENTITY_KEYS):
                mismatches.append(f"{split}/{name}")
                continue
            if meta.get("camera_world_to_view") == new["camera_world_to_view"]:
                skipped += 1
                continue
            meta["camera_world_to_view"] = new["camera_world_to_view"]
            meta["normal_convention"] = new["normal_convention"]
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp, path)
            updated += 1
    print(f"[add_camera_meta] updated {updated}, already up to date {skipped}, scene mismatches {len(mismatches)} {mismatches}")
    if mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
