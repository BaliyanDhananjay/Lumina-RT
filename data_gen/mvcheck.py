"""Motion-vector convention check on real frames: which channel pair / sign of Blender's Vector pass, used as a backward
displacement, warps frame t-1 onto frame t best.

Usage (project root):  RT\\Scripts\\python.exe data_gen\\mvcheck.py dataset\\train\\seq_0000 [--frame 1]

Prints the mean |albedo error| of every candidate (lower = better) on geometry inside an 8-pixel margin, and exits 1 unless
the winner is the rule src/warping.py uses: sample frame t-1 at (x + prev_dx, y - prev_dy) in top-down pixel coordinates,
i.e. channels (X, Y) with signs (+1, -1).
"""
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_exr import DEPTH_FAR, load_exr  # noqa: E402

EXPECTED = ("prev=(X,Y)", 1, -1)


def main():
    ap = argparse.ArgumentParser(description="Which Blender Vector-pass convention warps frame t-1 onto frame t best.")
    ap.add_argument("seq_dir", help="a sequence directory with frame_XXXX_seedA.exr files")
    ap.add_argument("--frame", type=int, default=1, help="frame t (>= 1), warped from frame t-1")
    args = ap.parse_args()
    if args.frame < 1:
        ap.error("--frame must be at least 1")
    f0 = load_exr(os.path.join(args.seq_dir, f"frame_{args.frame - 1:04d}_seedA.exr"))
    f1 = load_exr(os.path.join(args.seq_dir, f"frame_{args.frame:04d}_seedA.exr"))
    h, w = f1["albedo"].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = f1["vector"]
    mask = np.zeros((h, w), bool)
    mask[8:-8, 8:-8] = True
    mask &= f1["depth"][..., 0] < DEPTH_FAR  # geometry only: the sky carries no usable motion
    src, dst = f0["albedo"].mean(-1), f1["albedo"].mean(-1)

    def err(dx, dy):
        warped = map_coordinates(src, np.stack([yy + dy, xx + dx]), order=1, mode="nearest")
        return float(np.abs(warped - dst)[mask].mean())

    results = {("no warp", 0, 0): err(0.0 * xx, 0.0 * yy)}
    for name, (cx, cy) in (("prev=(X,Y)", (0, 1)), ("next=(Z,W)", (2, 3))):
        for sx in (1, -1):
            for sy in (1, -1):
                results[(name, sx, sy)] = err(sx * v[..., cx], sy * v[..., cy])
    for (name, sx, sy), e in results.items():
        print(f"{name:11s} sx={sx:+d} sy={sy:+d}  {e:.5f}")
    best = min(results, key=results.get)
    print(f"best: {best[0]} sx={best[1]:+d} sy={best[2]:+d} (src/warping.py uses {EXPECTED[0]} sx=+1 sy=-1)")
    sys.exit(0 if best == EXPECTED else 1)


if __name__ == "__main__":
    main()
