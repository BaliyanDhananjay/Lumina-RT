"""Mutation check: inject known bugs one at a time and confirm the test suites catch every one of them.

Usage (project root):  RT\\Scripts\\python.exe tests\\mutation_check.py

The repo is copied to a temporary directory (dataset/ and checkpoints/ are junctioned in, nothing is copied), so the working tree is never
touched. The unmutated copy must pass each target first; a mutation counts as CAUGHT when its target then fails (non-zero exit). Each
mutation is a one-line change that a real mistake could produce in the geometry, data, loss, training loop, export or runtime code.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPIED = ("src", "runtime", "tests", "configs", "data_gen")
LINKED = ("dataset", "checkpoints")

# (id, file, old text, new text, what the bug is, test target: unittest arguments run with -f = stop at the first failure)
MUTATIONS = [
    ("M1", "src/warping.py", "-vector[..., 1, :, :]", "vector[..., 1, :, :]",
     "Blender motion vector: image-frame y sign not flipped (y-up vs y-down)", ["tests/test_phase2.py"]),
    ("M2", "src/dataset.py", "CAM_TO_IMAGE = np.diag([1.0, -1.0, 1.0])", "CAM_TO_IMAGE = np.diag([1.0, 1.0, 1.0])",
     "view-space normals keep Blender's +Y up instead of the image frame", ["tests/test_phase2.py"]),
    ("M3", "src/losses.py", "radiance_l1(pred_a, noisy_b) + radiance_l1(pred_b, noisy_a)", "radiance_l1(pred_a, noisy_a) + radiance_l1(pred_b, noisy_b)",
     "Noise2Noise target = the SAME seed's noisy frame (independence lost)", ["tests/test_phase3.py", "TestNoise2NoisePairing"]),
    ("M4", "src/warping.py", "torch.exp(-alpha * (diff - shift).abs() / (depth + eps))", "torch.exp(-alpha * diff.abs() / (depth + eps))",
     "disocclusion mask without the camera-translation depth shift", ["tests/test_phase2.py"]),
    ("M5", "src/train.py", "hist = hist.detach()  # truncated BPTT", "hist = hist  # truncated BPTT",
     "recurrent history not detached at the TBPTT chunk boundary", ["tests/test_phase3.py", "TestUnroll"]),
    ("M6", "src/export_onnx.py", 'self.mode = "reflect" if self.pad_h < h and self.pad_w < w else "replicate"', 'self.mode = "replicate"',
     "ONNX export pads 1080p with replicate instead of the model's reflect pad", ["tests/test_phase4.py", "TestExport"]),
    ("M7", "runtime/denoiser_engine.py", "torch.cat([noisy, history, mask,", "torch.cat([history, noisy, mask,",
     "engine feeds the network history and noisy channels swapped", ["tests/test_phase5.py", "TestEngine"]),
]


def link(src, dst):
    if os.name == "nt":  # a directory junction needs no admin rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True, capture_output=True)
    else:
        os.symlink(src, dst, target_is_directory=True)


def run(work, args):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, *args, "-f"], cwd=work, env=env, capture_output=True, text=True, timeout=900)
    text = p.stdout + p.stderr
    failed = re.findall(r"^(?:FAIL|ERROR): (\w+) \(", text, flags=re.M)
    summary = re.findall(r"^(Ran \d+ tests? in [\d.]+s)", text, flags=re.M)
    return p.returncode, failed, (summary[-1] if summary else "no result"), time.perf_counter() - t0


def main():
    work = Path(tempfile.mkdtemp(prefix="lumina_mutation_"))
    try:
        for name in COPIED:
            shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
        for name in LINKED:
            link(ROOT / name, work / name)
        print(f"isolated copy: {work}\n", flush=True)
        targets = {tuple(m[5]) for m in MUTATIONS}
        print("baseline (unmutated copy) must pass every target:", flush=True)
        for target in sorted(targets):
            code, failed, summary, secs = run(work, list(target))
            print(f"  {' '.join(target):42s} {'PASS' if code == 0 else 'FAIL ' + str(failed)}  ({summary}, {secs:.0f} s wall)", flush=True)
            if code != 0:
                sys.exit("the unmutated copy does not pass: fix that before trusting any mutation result")
        print("\nmutations:", flush=True)
        caught = 0
        for mid, rel, old, new, what, target in MUTATIONS:
            original = (ROOT / rel).read_text(encoding="utf-8")
            if original.count(old) != 1:
                sys.exit(f"{mid}: expected exactly one occurrence of {old!r} in {rel}, found {original.count(old)}")
            (work / rel).write_text(original.replace(old, new), encoding="utf-8")
            try:
                code, failed, summary, secs = run(work, list(target))
            finally:
                (work / rel).write_text(original, encoding="utf-8")  # back to the original before the next mutation
            ok = code != 0
            caught += ok
            print(f"  {mid} {'CAUGHT' if ok else 'MISSED'}  {rel:28s} {what}\n      target {' '.join(target)} -> {', '.join(failed[:3]) or summary} ({secs:.0f} s)", flush=True)
        print(f"\n{caught}/{len(MUTATIONS)} injected bugs caught", flush=True)
        sys.exit(0 if caught == len(MUTATIONS) else 1)
    finally:
        for name in LINKED:  # remove the junctions first: rmtree must never be able to follow them into the real dataset
            p = work / name
            if p.exists():
                os.rmdir(p) if os.name == "nt" else p.unlink()
        if any((work / name).exists() for name in LINKED):
            print(f"WARNING: a junction to dataset/ or checkpoints/ is still in {work}; leaving the directory alone", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
