"""LuminaRT full dataset driver.

Renders every sequence listed in configs/default.yaml by launching render_sequence.py inside headless Blender,
one process per sequence:

    <dataset_dir>/train/seq_0000 ... seq_0179   (scene seed = index)
    <dataset_dir>/val/seq_0000   ... seq_0019   (scene seed = 1000 + index; also frame_0000_ref.exr @ 512 SPP)

Resumable: finished sequences (meta.json + every expected EXR) are skipped and render_sequence.py skips the
frames that already exist, so re-running after an interruption just continues. Blender runs with --factory-startup
(render settings never depend on the user's preferences) and --python-exit-code 1; an attempt that fails, hangs past
--timeout or leaves an incomplete sequence is retried once.

Usage (from the project root, with the RT venv):
    RT\\Scripts\\python.exe data_gen\\generate_dataset.py [--limit N] [--reference-spp 512] [--blender PATH] [--timeout S]
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
VAL_SEED_OFFSET = 1000


def find_blender(explicit=None):
    """--blender, else $LUMINART_BLENDER, else `blender` on PATH, else the newest C:\\Program Files\\Blender Foundation install."""
    if explicit:
        return explicit
    if os.environ.get("LUMINART_BLENDER"):
        return os.environ["LUMINART_BLENDER"]
    if shutil.which("blender"):
        return shutil.which("blender")
    version = lambda p: tuple(int(n) for n in re.findall(r"\d+", Path(p).parent.name))  # "Blender 5.10" > "Blender 5.3"
    found = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), key=version)
    if not found:
        sys.exit("Blender not found; pass --blender, set LUMINART_BLENDER or put blender on PATH")
    return found[-1]


def blender_command(blender, script, *script_args, flags=()):
    """Headless Blender running `script`. --factory-startup: the user's startup file, preferences and add-ons cannot change
    render settings (bounces per ray type, clamping, filter, colour management); --python-exit-code 1: an exception in
    the script fails the process instead of exiting 0. `flags`: further Blender options (scripts/render_and_denoise.py adds
    --disable-autoexec), placed before --python."""
    return [blender, "--background", "--factory-startup", *flags, "--python-exit-code", "1", "--python", str(script), "--",
            *map(str, script_args)]


def expected_files(seq_len, with_ref):
    names = [f"frame_{t:04d}_seed{s}.exr" for t in range(seq_len) for s in "AB"]
    return names + (["frame_0000_ref.exr"] if with_ref else [])


def is_complete(seq_dir, seq_len, with_ref):
    meta = seq_dir / "meta.json"
    if not meta.exists():
        return False
    try:
        if json.loads(meta.read_text()).get("frames_rendered") != seq_len:
            return False
    except (ValueError, OSError):
        return False
    return all((seq_dir / n).exists() for n in expected_files(seq_len, with_ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--blender", default=None)
    ap.add_argument("--reference-spp", type=int, default=512, help="SPP of the per-validation-scene reference frame")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sequences of each split (smoke test)")
    ap.add_argument("--out", default=None, help="override dataset_dir")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds per Blender attempt before it counts as failed")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)["data"]
    out_root = Path(args.out or ROOT / cfg["dataset_dir"]).resolve()
    seq_len, (res_w, res_h) = cfg["frames_per_sequence"], cfg["render_resolution"]
    if res_w != res_h:
        sys.exit(f"render_resolution must be square (render_sequence.py renders resolution x resolution), got {res_w} x {res_h}")
    if cfg["num_train_sequences"] > VAL_SEED_OFFSET:
        sys.exit(f"more than {VAL_SEED_OFFSET} training sequences would reuse the validation scene seeds")
    res = res_w
    blender = find_blender(args.blender)
    script = Path(__file__).resolve().parent / "render_sequence.py"

    jobs = []  # (split, index, scene_seed, with_ref)
    for split, count, offset, with_ref in (("train", cfg["num_train_sequences"], 0, False),
                                           ("val", cfg["num_val_sequences"], VAL_SEED_OFFSET, args.reference_spp > 0)):
        for i in range(count if args.limit is None else min(count, args.limit)):
            jobs.append((split, i, offset + i, with_ref))

    out_root.mkdir(parents=True, exist_ok=True)
    log = open(out_root / "generation.log", "a", buffering=1)
    print(f"blender: {blender}\noutput : {out_root}\njobs   : {len(jobs)} sequences x {seq_len} frames x 2 seeds @ {res}px")
    t_start, done, skipped, failed = time.time(), 0, 0, []

    for n, (split, i, seed, with_ref) in enumerate(jobs, 1):
        seq_dir = out_root / split / f"seq_{i:04d}"
        tag = f"{split}/seq_{i:04d}"
        if is_complete(seq_dir, seq_len, with_ref):
            skipped += 1
            continue
        cmd = blender_command(blender, script, "--seed", seed, "--out", seq_dir, "--seq-len", seq_len, "--resolution", res,
                              *(("--reference-spp", args.reference_spp) if with_ref else ()))
        ok = False
        for attempt in (1, 2):
            log.write(f"\n===== {tag} seed={seed} attempt={attempt} {time.strftime('%H:%M:%S')}\n")
            log.flush()  # before Blender appends to the same file
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                log.write(f"\n===== {tag}: no result after {args.timeout:.0f} s, Blender killed\n")
                rc = None
            if rc == 0 and is_complete(seq_dir, seq_len, with_ref):
                ok = True
                break
        if ok:
            done += 1
        else:
            failed.append(tag)
            print(f"[FAIL] {tag} (see generation.log)")
        rendered = done + len(failed)
        if rendered and (rendered % 10 == 0 or n == len(jobs)):
            el = time.time() - t_start
            eta = el / rendered * (len(jobs) - skipped - rendered)
            print(f"[{n}/{len(jobs)}] rendered {done}, skipped {skipped}, failed {len(failed)} | {el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left")

    print(f"finished: rendered {done}, skipped (already complete) {skipped}, failed {len(failed)} in {(time.time() - t_start) / 60:.1f} min")
    if failed:
        print("failed sequences:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
