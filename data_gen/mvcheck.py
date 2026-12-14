"""Motion-vector convention check: which channel pair / sign best warps frame 0 onto frame 1.

Usage: python data_gen/mvcheck.py <dir containing frame_0000_seedA.exr and frame_0001_seedA.exr>
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_exr import load_exr
from scipy.ndimage import map_coordinates
d = sys.argv[1]
f0 = load_exr(os.path.join(d, "frame_0000_seedA.exr")); f1 = load_exr(os.path.join(d, "frame_0001_seedA.exr"))
H, W = f1["albedo"].shape[:2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
v = f1["vector"]
geo = (f1["depth"][...,0] < 30) & (f0["depth"][...,0].min() < 30)
m = np.zeros((H,W),bool); m[8:-8, 8:-8] = True; m &= geo
tgt = f0["albedo"].mean(-1)
def err(dx, dy):
    s = np.stack([yy+dy, xx+dx])
    samp = map_coordinates(tgt, s, order=1, mode="nearest")
    return np.abs(samp - f1["albedo"].mean(-1))[m].mean()
print("no warp           ", err(0*xx, 0*yy))
for name, (a, b) in {"prev=(X,Y)":(0,1), "next=(Z,W)":(2,3)}.items():
    for sx in (1,-1):
        for sy in (1,-1):
            print(f"{name:11s} sx={sx:+d} sy={sy:+d}", err(sx*v[...,a], sy*v[...,b]))
