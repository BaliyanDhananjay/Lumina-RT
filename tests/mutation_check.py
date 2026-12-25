"""Mutation check: inject known bugs one at a time and confirm that the test written for each of them catches it.

Usage (project root):  RT\\Scripts\\python.exe tests\\mutation_check.py [--only M3,M8]

src/, runtime/, tests/, configs/, data_gen/ and checkpoints/ are copied to a temporary directory and the copy's config points
at the real dataset/ (read only, nothing is linked), so neither the working tree nor the real checkpoints can be touched.
Every mutation is a one-line change that a real mistake could produce, and names the test that must catch it. The harness
first checks that every mutation's anchor text occurs exactly once, then runs each target test on the unmutated copy (it
must pass, not be skipped), then applies one mutation at a time. A mutation counts as CAUGHT only when exactly its target
test fails; a timeout, a crash without a test result, a skip or a setUpClass error is reported as a PROBLEM, never as a
catch. Exit code 0 = every mutation caught.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPIED = ("src", "runtime", "tests", "configs", "data_gen", "checkpoints")
TIMEOUT = 900  # seconds per test run

# (id, file, old text, new text, what the bug is, test file, test that must catch it)
MUTATIONS = [
    ("M1", "src/warping.py", "-vector[..., 1, :, :]", "vector[..., 1, :, :]",
     "Blender motion vector: image-frame y sign not flipped (y-up vs y-down)",
     "tests/test_phase2.py", "TestAugmentation.test_augmented_warp_still_matches_the_augmented_frame"),
    ("M2", "src/dataset.py", "CAM_TO_IMAGE = np.diag([1.0, -1.0, 1.0])", "CAM_TO_IMAGE = np.diag([1.0, 1.0, 1.0])",
     "view-space normals keep Blender's +Y up instead of the image frame",
     "tests/test_phase2.py", "TestAugmentation.test_normal_rules_agree_with_the_geometry_for_every_flip_and_rotation"),
    ("M3", "src/losses.py", "radiance_l1(pred_a, noisy_b) + radiance_l1(pred_b, noisy_a)", "radiance_l1(pred_a, noisy_a) + radiance_l1(pred_b, noisy_b)",
     "Noise2Noise L1 target = the SAME seed's noisy frame (independence lost)",
     "tests/test_phase3.py", "TestNoise2NoisePairing.test_loss_pairs_each_prediction_with_the_other_seed"),
    ("M4", "src/warping.py", "torch.exp(-alpha * (diff - shift).abs() / (depth + eps))", "torch.exp(-alpha * diff.abs() / (depth + eps))",
     "disocclusion mask without the camera-translation depth shift",
     "tests/test_phase2.py", "TestWarping.test_mask_is_high_on_static_geometry_and_low_on_a_disocclusion"),
    ("M5", "src/train.py", "hist = hist.detach()  # truncated BPTT", "hist = hist  # truncated BPTT",
     "recurrent history not detached at the TBPTT chunk boundary",
     "tests/test_phase3.py", "TestUnroll.test_chunked_backward_equals_one_graph_with_the_same_truncation"),
    ("M6", "src/export_onnx.py", 'self.mode = "reflect" if self.pad_h < h and self.pad_w < w else "replicate"', 'self.mode = "replicate"',
     "ONNX export pads 1080p with replicate instead of the model's reflect pad",
     "tests/test_phase4.py", "TestExport.test_ort_cuda_matches_pytorch_in_fp32_and_fp16"),
    ("M7", "runtime/denoiser_engine.py", "torch.cat([noisy, history, mask,", "torch.cat([history, noisy, mask,",
     "engine feeds the network history and noisy channels swapped",
     "tests/test_phase5.py", "TestEngine.test_network_input_matches_the_training_pipeline"),
    ("M8", "src/losses.py", "relative_l2(lin(pred_a), lin(noisy_b).clamp(max=clamp), eps)", "relative_l2(lin(pred_a), lin(noisy_a).clamp(max=clamp), eps)",
     "relative-L2 (the shipped recipe's main term) scores run A against its own seed",
     "tests/test_phase3.py", "TestNoise2NoisePairing.test_the_shipped_recipe_pairs_relative_l2_across_the_seeds_and_temporal_within_each_run"),
    ("M9", "src/train.py", "    scaler.unscale_(optimizer)\n    gnorm = clip_grad_norm_(", "    gnorm = clip_grad_norm_(",
     "fp16 gradients clipped while still multiplied by the GradScaler's scale",
     "tests/test_phase3.py", "TestGradientAccumulation.test_optimizer_step_unscales_before_it_clips"),
    ("M10", "src/train.py", ".mean()) * size / (frames - 1)", ".mean()) * size / frames",
     "flicker metric averaged over T instead of the T - 1 frames that have a predecessor",
     "tests/test_phase3.py", "TestValidationMetricValues.test_bias_and_flicker_on_a_known_clip"),
    ("M11", "src/dataset.py", "int(torch.randint(0, 4, ()))", "0",
     "training augmentation never rotates",
     "tests/test_phase2.py", "TestDataset.test_training_items_draw_every_flip_rotation_and_varied_crops"),
    ("M12", "src/train.py", "for p in (last_path, best_path) if p.exists()", "for p in (last_path,) if p.exists()",
     "a fresh run overwrites an existing best_<tag>.pt",
     "tests/test_phase3.py", "TestTrainCommandLine.test_a_fresh_run_never_overwrites_an_existing_best_checkpoint"),
]


def kill_tree(proc):
    if os.name == "nt":  # the test may have started processes of its own (train.py, the viewer self-test)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run(work, test_file, test):
    """-> (status, detail, seconds); status: PASS | FAIL (the named test failed) | PROBLEM."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, test_file, test], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = proc.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        proc.communicate()
        return "PROBLEM", f"timeout after {TIMEOUT} s", time.perf_counter() - t0
    secs = time.perf_counter() - t0
    failed = re.findall(r"^(FAIL|ERROR): (\w+) \(", out, flags=re.M)
    ran = re.findall(r"^Ran (\d+) tests? in", out, flags=re.M)
    if not ran or int(ran[-1]) == 0:
        return "PROBLEM", "no test result (crash?): " + " | ".join(out.strip().splitlines()[-3:])[:300], secs
    if re.search(r"\.\.\. skipped|skipped=\d+", out):
        return "PROBLEM", "the test was skipped", secs
    method = test.rsplit(".", 1)[-1]
    if proc.returncode == 0 and not failed:
        return "PASS", f"Ran {ran[-1]}", secs
    if any(name == method for _, name in failed):
        kind = next(k for k, name in failed if name == method)
        return "FAIL", kind, secs
    return "PROBLEM", f"exit code {proc.returncode}, failures {failed}", secs


def main():
    ap = argparse.ArgumentParser(description="Inject known bugs and check that their tests catch them.")
    ap.add_argument("--only", default=None, help="comma list of mutation ids, e.g. M3,M8")
    args = ap.parse_args()
    mutations = MUTATIONS if not args.only else [m for m in MUTATIONS if m[0] in {s.strip() for s in args.only.split(",")}]
    if not mutations:
        sys.exit(f"no mutation matches --only {args.only!r}")

    work = Path(tempfile.mkdtemp(prefix="lumina_mutation_"))
    try:
        for name in COPIED:
            shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
        cfg = work / "configs" / "default.yaml"
        text = cfg.read_text(encoding="utf-8")
        line = re.findall(r'^  dataset_dir: .*$', text, flags=re.M)
        if len(line) != 1:
            sys.exit("configs/default.yaml: expected exactly one 'dataset_dir:' line")
        cfg.write_text(text.replace(line[0], f'  dataset_dir: "{(ROOT / "dataset").as_posix()}"'), encoding="utf-8")
        print(f"isolated copy: {work} (dataset read from {ROOT / 'dataset'})\n", flush=True)

        originals = {}
        for mid, rel, old, *_ in mutations:  # every anchor first: a stale one must not surface after an hour of test runs
            originals.setdefault(rel, (work / rel).read_text(encoding="utf-8"))
            if originals[rel].count(old) != 1:
                sys.exit(f"{mid}: expected exactly one occurrence of {old!r} in {rel}, found {originals[rel].count(old)}")

        targets = sorted({(m[5], m[6]) for m in mutations})
        print("baseline: every target test must pass on the unmutated copy", flush=True)
        for test_file, test in targets:
            status, detail, secs = run(work, test_file, test)
            print(f"  {status:7s} {test_file} {test} ({detail}, {secs:.0f} s)", flush=True)
            if status != "PASS":
                sys.exit("the unmutated copy does not pass: fix that before trusting any mutation result")

        print("\nmutations:", flush=True)
        caught, problems = 0, []
        for mid, rel, old, new, what, test_file, test in mutations:
            (work / rel).write_text(originals[rel].replace(old, new), encoding="utf-8")
            try:
                status, detail, secs = run(work, test_file, test)
            finally:
                (work / rel).write_text(originals[rel], encoding="utf-8")  # back to the original before the next mutation
            verdict = {"FAIL": "CAUGHT", "PASS": "MISSED"}.get(status, "PROBLEM")
            caught += verdict == "CAUGHT"
            if verdict == "PROBLEM":
                problems.append(mid)
            print(f"  {mid:3s} {verdict:7s} {rel:28s} {what}\n      {test_file} {test.split('.')[-1]} -> {detail} ({secs:.0f} s)", flush=True)
        print(f"\n{caught}/{len(mutations)} injected bugs caught" + (f"; harness problems: {', '.join(problems)}" if problems else ""), flush=True)
        sys.exit(0 if caught == len(mutations) else 1)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # nothing in the copy links outside it


if __name__ == "__main__":
    main()
