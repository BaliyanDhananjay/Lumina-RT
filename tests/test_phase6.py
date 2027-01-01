"""Phase 6 tests: the standalone EXR sequence denoiser (runtime/denoise_seq.py) and the Blender -> LuminaRT bridge
(scripts/render_and_denoise.py, scripts/blender_export_passes.py, tests/make_unseen_scene.py).

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_phase6.py
Classes and what they need:
    TestInputValidation, TestSanitation, TestRunPolicies,  nothing but the repository (synthetic EXRs, a stand-in Blender script, ffmpeg stubs);
    TestStabilityGuardUnits                                the stability guard's pure functions on the CPU, display_safe, the exporter's bytecode setting;
    TestBridgeHelpers                                      the few that run a whole stand-in bridge (a few TestInputValidation tests, all
                                                           of TestBridgeUnits) also need checkpoints/luminart_512_fp16.onnx and skip without it
    TestDenoiseSeq, TestStabilityGuard, TestBridgeEndToEnd a CUDA GPU, checkpoints/luminart_512_fp16.onnx, dataset/val/seq_0019
    TestBlenderIntegration                                 ... and Blender (LUMINART_BLENDER, PATH or C:\\Program Files\\Blender Foundation);
                                                           skipped, with the reason, when any of it is missing
The Blender tests build brand-new scenes in a temporary folder (tests/make_unseen_scene.py), never touch dataset/ (they only read it) and
check that the .blend is byte-identical after every run. On a clone without checkpoints/ and dataset/ nothing here fails: what cannot run is skipped.
"""
import _thread
import ast
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import OpenEXR
import torch  # before onnxruntime (denoiser_engine)

ROOT = Path(__file__).resolve().parent.parent
for sub in ("data_gen", "src", "runtime", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
import denoise_seq as S  # noqa: E402
import denoiser_engine as D  # noqa: E402
import render_and_denoise as R  # noqa: E402
from verify_exr import REQUIRED_CHANNELS, inspect_exr, load_exr  # noqa: E402

ONNX = {name: ROOT / "checkpoints" / spec[2] for name, spec in S.PRESETS.items()}
SEQ19 = next((p for p in D.list_sequences() if p.name == "seq_0019"), None)
HAVE_GPU = torch.cuda.is_available() and ONNX["512"].exists() and SEQ19 is not None
NEED_GPU = "needs CUDA, checkpoints/luminart_512_fp16.onnx and dataset/val/seq_0019"
NEED_512 = "needs checkpoints/luminart_512_fp16.onnx"  # S.run and the bridge read the static graph before anything else


def find_blender():
    """Like data_gen/generate_dataset.find_blender, but None instead of an exit when there is no Blender."""
    for candidate in (os.environ.get("LUMINART_BLENDER"), shutil.which("blender")):
        if candidate and Path(candidate).exists():
            return candidate
    found = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"))
    return found[-1] if found else None


BLENDER = find_blender()
HAVE_BLENDER = HAVE_GPU and BLENDER is not None
NEED_BLENDER = NEED_GPU + " and Blender (LUMINART_BLENDER, PATH or C:\\Program Files\\Blender Foundation)"
quiet = lambda *a, **k: None  # noqa: E731


# --------------------------------------------------------------------------- #
# helpers: synthetic and real pass sequences
# --------------------------------------------------------------------------- #
def write_pass_exr(path, noisy, albedo, normal, depth, vector, drop=()):
    """A Blender-layout multi-part EXR (parts ViewLayer.Combined, .Depth, .Normal, .Vector, .Diffuse Color, .Glossy Color) from float32
    arrays; `drop`: short channel names such as 'Depth.Z' to leave out."""
    h, w = depth.shape
    ones = np.ones((h, w), np.float32)
    comps = {"Combined": {"R": noisy[..., 0], "G": noisy[..., 1], "B": noisy[..., 2], "A": ones}, "Depth": {"Z": depth},
             "Normal": {"X": normal[..., 0], "Y": normal[..., 1], "Z": normal[..., 2]},
             "Vector": {"X": vector[..., 0], "Y": vector[..., 1], "Z": vector[..., 2], "W": vector[..., 3]},
             "Diffuse Color": {"R": albedo[..., 0], "G": albedo[..., 1], "B": albedo[..., 2]},
             "Glossy Color": {"R": 0 * ones, "G": 0 * ones, "B": 0 * ones}}
    parts = []
    for part, chans in comps.items():
        kept = {f"ViewLayer.{part}.{c}": np.ascontiguousarray(a, np.float32) for c, a in chans.items() if f"{part}.{c}" not in drop}
        if kept:
            parts.append(OpenEXR.Part({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, kept, f"ViewLayer.{part}"))
    with OpenEXR.File(parts) as f:
        f.write(str(path))


def synthetic(h=24, w=32, seed=0):
    rng = np.random.default_rng(seed)
    return dict(noisy=(rng.random((h, w, 3)) * 2).astype(np.float32), albedo=np.full((h, w, 3), 0.5, np.float32),
                normal=np.broadcast_to(np.array([0, 0, 1], np.float32), (h, w, 3)).copy(), depth=np.full((h, w), 5.0, np.float32),
                vector=np.zeros((h, w, 4), np.float32))


def flat512(depth=5.0):
    return dict(noisy=np.full((512, 512, 3), 0.5, np.float32), albedo=np.full((512, 512, 3), 0.5, np.float32),
                normal=np.broadcast_to(np.array([0, 0, 1], np.float32), (512, 512, 3)).copy(), depth=np.full((512, 512), depth, np.float32),
                vector=np.zeros((512, 512, 4), np.float32))


IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def write_sequence(dst, frames, meta=None, drop=()):
    """frame_XXXX_seedA.exr for every dict of arrays in `frames` plus a meta.json (identity rotations unless `meta` overrides keys)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for i, arrays in enumerate(frames):
        write_pass_exr(dst / f"frame_{i:04d}_seedA.exr", **arrays, drop=drop)
    body = {"seq_len": len(frames), "frames_rendered": len(frames), "camera_world_to_view": [IDENTITY] * len(frames)}
    body.update(meta or {})
    (dst / "meta.json").write_text(json.dumps(body))
    return dst


def copy_real(dst, indices, refs=False, labels=None):
    """A sequence of real validation frames (seq_0019, index % 8) renumbered from 0; their camera rotations come along."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((SEQ19 / "meta.json").read_text())
    rot = []
    for i, t in enumerate(indices):
        shutil.copyfile(SEQ19 / f"frame_{t % 8:04d}_seedA.exr", dst / f"frame_{i:04d}_seedA.exr")
        if refs:
            shutil.copyfile(SEQ19 / f"frame_{t % 8:04d}_ref.exr", dst / f"frame_{i:04d}_ref.exr")
        rot.append(meta["camera_world_to_view"][t % 8])
    body = {"seq_len": len(indices), "frames_rendered": len(indices), "camera_world_to_view": rot}
    if labels:
        body["blender_frames"] = list(labels)
    (dst / "meta.json").write_text(json.dumps(body))
    return dst


def read_exr(path):
    return np.asarray(list(OpenEXR.File(str(path)).parts[0].channels.values())[0].pixels)


def args_for(inp, out, *extra):
    return S.parse_args(["--input", str(inp), "--output", str(out), *map(str, extra)])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_frames(indices):
    """Arrays (what write_sequence takes) of real validation frames of seq_0019 (index % 8) and their camera rotations."""
    rotations = json.loads((SEQ19 / "meta.json").read_text())["camera_world_to_view"]
    frames = []
    for t in indices:
        src = load_exr(SEQ19 / f"frame_{t % 8:04d}_seedA.exr")
        frames.append(dict(noisy=src["noisy"].copy(), albedo=src["albedo"].copy(), normal=src["normal"].copy(), depth=src["depth"][..., 0].copy(),
                           vector=src["vector"].copy()))
    return frames, [rotations[t % 8] for t in indices]


def static_frame(kind, level, index, p=0.3, size=512):
    """A synthetic frame of a locked-off camera: a flat grey wall facing the camera (albedo 0.8, depth 5, zero motion, exponential 1-SPP noise of mean
    0.8, fresh noise per frame index) with a 64 x 64 patch at rows / columns 192 .. 255. kind 'emitter': an emissive square of radiance `level`
    (albedo 0, noise-free); kind 'glint': a chrome-like patch (albedo 0.9) whose pixels are hit with probability p and then read `level`."""
    g = torch.Generator().manual_seed(1000 + index)
    albedo = torch.full((3, size, size), 0.8)
    noisy = 0.8 * -torch.log(torch.rand(3, size, size, generator=g).clamp_min(1e-6))
    patch = (slice(192, 256), slice(192, 256))
    if kind == "emitter":
        albedo[:, patch[0], patch[1]] = 0.0
        noisy[:, patch[0], patch[1]] = level
    else:
        albedo[:, patch[0], patch[1]] = 0.9
        hit = (torch.rand(1, 64, 64, generator=g) < p).float()
        noisy[:, patch[0], patch[1]] = hit * level + (1 - hit) * 1e-3
    normal = torch.zeros(3, size, size)
    normal[2] = 1.0
    return D.Frame(noisy=noisy, albedo=albedo, normal=normal, depth=torch.full((1, size, size), 5.0 / 30.0), flow=torch.zeros(2, size, size),
                   index=index, seq=f"static-{kind}-{level:g}")


def display_u8(linear_hwc, exposure):
    """The uint8 PNG pixels the tool writes for a linear float32 [H, W, 3] image at this exposure (train.display: ACES filmic + sRGB)."""
    import train as T
    image = torch.from_numpy(np.ascontiguousarray(linear_hwc, np.float32)).permute(2, 0, 1)[None]
    return T._uint8(T.display(image, torch.full((1, 1, 1, 1), float(exposure)))[0])


def load_png(path):
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def panel_halves(path, size=512):
    """(1-SPP input, LuminaRT) uint8 halves of a compare_XXXX.png, below its title bar."""
    panel = load_png(path)
    bar = panel.shape[0] - size
    return panel[bar:, :size], panel[bar:, size:]


def max_diff(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


# --------------------------------------------------------------------------- #
# the standalone denoiser: input validation (no GPU)
# --------------------------------------------------------------------------- #
class TestInputValidation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    @unittest.skipUnless(ONNX["512"].exists(), NEED_512)
    def test_a_resolution_that_does_not_match_the_graph_is_rejected_loudly(self):
        seq = write_sequence(self.tmp / "in", [synthetic(24, 32)])
        with self.assertRaises(S.InputError) as cm:
            S.run(args_for(seq, self.tmp / "out"), log=quiet)
        msg = str(cm.exception)
        self.assertIn("32x24", msg)                                              # what the frames are
        self.assertIn("512x512", msg)                                            # what the static graph expects ...
        self.assertIn("height x width = 512 x 512", msg)
        for preset in ("512", "720p", "1080p"):                                  # ... and every available preset
            self.assertIn(f"{preset} =", msg)
        self.assertIn("never resized", msg)
        self.assertFalse((self.tmp / "out").exists(), "nothing may be written before the input is accepted")

    @unittest.skipUnless(ONNX["512"].exists() and ONNX["720p"].exists(), "needs checkpoints/luminart_512_fp16.onnx and luminart_720p_fp16.onnx")
    def test_frames_of_a_preset_size_name_the_graph_to_use(self):
        seq = write_sequence(self.tmp / "in", [dict(noisy=np.zeros((720, 1280, 3), np.float32), albedo=np.zeros((720, 1280, 3), np.float32),
                                                    normal=np.zeros((720, 1280, 3), np.float32), depth=np.full((720, 1280), 1e10, np.float32),
                                                    vector=np.zeros((720, 1280, 4), np.float32))])
        with self.assertRaisesRegex(S.InputError, r"use  --onnx 720p"):
            S.run(args_for(seq, self.tmp / "out"), log=quiet)
        graph = S.graph_info(ONNX["720p"])
        self.assertEqual((graph["width"], graph["height"]), (1280, 720))         # read from the file, no GPU session

    def test_missing_meta_missing_frames_missing_passes_and_a_bad_rotation_are_each_reported(self):
        seq = write_sequence(self.tmp / "a", [synthetic(), synthetic()])
        (seq / "meta.json").unlink()
        with self.assertRaisesRegex(S.InputError, "meta.json is missing.*camera_world_to_view"):
            S.read_sequence(seq)
        seq = write_sequence(self.tmp / "b", [synthetic(), synthetic()])
        (seq / "frame_0001_seedA.exr").unlink()
        with self.assertRaisesRegex(S.InputError, r"1 of the 2 frames.*frame_0001_seedA.exr"):
            S.read_sequence(seq)
        seq = write_sequence(self.tmp / "c", [synthetic()], drop=("Vector.X",))
        with self.assertRaisesRegex(S.InputError, r"lacks the pass channel\(s\) \['Vector.X'\]"):
            S.read_sequence(seq)
        seq = write_sequence(self.tmp / "d", [synthetic()], meta={"camera_world_to_view": [[[2.0, 0, 0], [0, 1, 0], [0, 0, 1]]]})
        with self.assertRaisesRegex(S.InputError, "not a rotation"):
            S.read_sequence(seq)
        seq = write_sequence(self.tmp / "e", [synthetic(), synthetic(20, 20)])
        with self.assertRaisesRegex(S.InputError, "frame 0 is 32x24"):
            S.read_sequence(seq)
        with self.assertRaisesRegex(S.InputError, "is not a directory"):
            S.read_sequence(self.tmp / "nope")

    def test_required_channels_are_exactly_what_load_exr_needs(self):
        """inspect_exr's contract (REQUIRED_CHANNELS) and load_exr must agree: dropping any one channel is caught by both."""
        for channel in REQUIRED_CHANNELS:
            path = self.tmp / f"{channel.replace(' ', '_')}.exr"
            write_pass_exr(path, **synthetic(), drop=(channel,))
            _, _, present = inspect_exr(path)
            self.assertNotIn(channel, present, channel)
            with self.assertRaises(KeyError, msg=f"load_exr accepted a file without {channel}"):
                load_exr(path)
        full = self.tmp / "full.exr"
        write_pass_exr(full, **synthetic(10, 12))
        width, height, present = inspect_exr(full)
        self.assertEqual((width, height), (12, 10))
        self.assertTrue(set(REQUIRED_CHANNELS) <= present)
        load_exr(full)                                                           # and the complete file loads
        (self.tmp / "x.exr").write_text("not an exr")
        with self.assertRaisesRegex(ValueError, "cannot be read as an OpenEXR"):
            inspect_exr(self.tmp / "x.exr")

    def test_cut_frame_numbers_map_to_files_and_unknown_cuts_are_errors(self):
        self.assertEqual(S.resolve_cuts([9, 17], list(range(1, 25))), [8, 16])                  # Blender frames 1..24: frame 9 = file 8
        self.assertEqual(S.resolve_cuts([101], [100, 101, 102]), [1])
        self.assertEqual(S.resolve_cuts([], [0, 1]), [])
        with self.assertRaisesRegex(S.InputError, r"\[30\].*frames 1 \.\. 24"):
            S.resolve_cuts([30], list(range(1, 25)))
        self.assertEqual(S.parse_frame_list("9, 17,9"), [9, 17])
        self.assertEqual(S.parse_frame_list(""), [])
        with self.assertRaises(SystemExit):                                       # argparse: a clear usage error, not a traceback
            with contextlib.redirect_stderr(io.StringIO()):
                S.parse_args(["--input", "a", "--output", "b", "--cut-frames", "x"])
        self.assertEqual(S.exposure_arg("auto"), "auto")
        self.assertEqual(S.exposure_arg("1.5"), 1.5)
        for bad in ("0", "-1", "inf", "nan", "x"):
            with self.assertRaises(Exception, msg=bad):
                S.exposure_arg(bad)

    def test_blender_frame_numbers_label_the_frames_and_must_be_distinct(self):
        seq = write_sequence(self.tmp / "in", [synthetic(), synthetic(), synthetic()], meta={"blender_frames": [101, 102, 103]})
        self.assertEqual(S.read_sequence(seq).labels, [101, 102, 103])
        seq = write_sequence(self.tmp / "in2", [synthetic(), synthetic()], meta={"blender_frames": [5, 5]})
        with self.assertRaisesRegex(S.InputError, "distinct"):
            S.read_sequence(seq)
        self.assertEqual(S.read_sequence(write_sequence(self.tmp / "in3", [synthetic()])).labels, [0])

    def test_outputs_in_dataset_checkpoints_or_runs_are_refused_unless_overridden(self):
        for name in ("dataset", "checkpoints", "runs"):
            for sub in ("", "x/y"):
                target = ROOT / name / sub
                with self.assertRaisesRegex(S.InputError, "refusing to write"):
                    S.check_output_dir(target)
                self.assertEqual(S.check_output_dir(target, allow_protected=True), target.resolve())
        configured = yaml_dataset_dir()
        with self.assertRaisesRegex(S.InputError, "refusing to write"):
            S.check_output_dir(configured / "val")
        self.assertEqual(S.check_output_dir(self.tmp / "ok"), (self.tmp / "ok").resolve())
        self.assertEqual(S.check_output_dir(ROOT / "dataset_elsewhere"), (ROOT / "dataset_elsewhere").resolve())     # a prefix is not a parent
        (self.tmp / "file").write_text("x")
        with self.assertRaisesRegex(S.InputError, "not a directory"):
            S.check_output_dir(self.tmp / "file")

    @unittest.skipUnless(ONNX["512"].exists(), NEED_512)
    def test_a_protected_output_is_refused_through_run_before_anything_is_decoded(self):
        seq = write_sequence(self.tmp / "in", [flat512()])
        with self.assertRaisesRegex(S.InputError, "refusing to write"):
            S.run(args_for(seq, ROOT / "runs" / "nope"), log=quiet)
        self.assertFalse((ROOT / "runs" / "nope").exists())

    def make_junction(self, link, target):
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        if done.returncode != 0:
            self.skipTest(f"cannot create a directory junction here: {(done.stderr or done.stdout).strip()}")

    def admin_share(self, path):
        """The \\\\localhost\\C$\\... spelling of a local path, or skip when this machine does not allow it (it needs the administrative share)."""
        drive, rest = os.path.splitdrive(str(path))
        alias = f"\\\\localhost\\{drive[:1]}${rest}"
        if not os.path.exists(os.path.dirname(alias)):
            self.skipTest(r"\\localhost\C$ is not reachable on this machine")
        return alias

    def test_aliases_of_a_protected_folder_are_refused_by_identity(self):
        """Path.resolve() keeps a \\\\?\\ prefix and a \\\\localhost\\C$ share as they are, so the two spellings of a protected folder do not
        match as text; every ancestor of the output is compared with the protected folder by os.path.samefile as well."""
        prot = self.tmp / "prot"
        (prot / "sub").mkdir(parents=True)
        (self.tmp / "elsewhere").mkdir()
        with mock.patch.object(S, "protected_dirs", lambda: [prot]):
            spellings = {"plain, new folder": prot / "new" / "deeper", "plain, existing folder": prot / "sub", "the folder itself": prot,
                         "extended-length prefix": "\\\\?\\" + str(prot / "new"), "extended-length prefix, existing": "\\\\?\\" + str(prot / "sub")}
            try:
                spellings["administrative share"] = self.admin_share(prot / "new")
            except unittest.SkipTest:
                pass
            for name, alias in spellings.items():
                with self.subTest(name), self.assertRaisesRegex(S.InputError, "refusing to write"):
                    S.check_output_dir(alias)
                S.check_output_dir(alias, allow_protected=True)                  # the override still works for every spelling
            for alias in (self.tmp / "elsewhere" / "x", "\\\\?\\" + str(self.tmp / "elsewhere" / "x"), self.tmp / "prot_not_a_parent"):
                S.check_output_dir(alias)                                        # a folder next to it (even one whose name starts with it) is fine
        # a protected folder that does not exist (runs/ and dataset/ on a fresh clone) is still guarded, by the text of the path alone
        with mock.patch.object(S, "protected_dirs", lambda: [self.tmp / "not_there"]):
            for alias in (self.tmp / "not_there" / "x", "\\\\?\\" + str(self.tmp / "not_there" / "x"), "\\\\?\\" + str(self.tmp / "NOT_THERE")):
                with self.subTest(alias), self.assertRaisesRegex(S.InputError, "refusing to write"):
                    S.check_output_dir(alias)

    def test_a_junction_to_a_protected_folder_is_seen_through_by_the_ancestor_walk(self):
        """The output is not resolved here and does not exist: only an ancestor of it (the junction) is the protected folder."""
        prot, link = self.tmp / "prot", self.tmp / "link"
        prot.mkdir()
        self.make_junction(link, prot)
        try:
            child = link / "a" / "b"
            self.assertFalse(Path(S._plain(child)).is_relative_to(S._plain(prot)), "premise: the text of the two paths does not match")
            self.assertTrue(S._inside(child, prot))
            self.assertTrue(S._inside(link, prot))
            self.assertFalse(S._inside(self.tmp / "other" / "x", prot))
            self.assertFalse(S._inside(self.tmp / "prot_elsewhere", prot))
            self.assertFalse(S._inside(prot.parent, prot), "the parent of a protected folder is not inside it")
        finally:
            subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True)      # the junction only, never what it points to

    def test_input_exrs_are_never_overwritten(self):
        seq = write_sequence(self.tmp / "in", [synthetic()])
        inputs = [seq / "frame_0000_seedA.exr", seq / "meta.json"]
        S.check_no_input_overwrite(seq, ["denoised_0000.exr", "report.json"], inputs)           # output next to the input: other names, fine
        with self.assertRaisesRegex(S.InputError, "overwrite input files"):
            S.check_no_input_overwrite(seq, ["denoised_0000.exr", "frame_0000_seedA.exr"], inputs)
        with self.assertRaisesRegex(S.InputError, "overwrite input files"):
            S.check_no_input_overwrite(seq, ["meta.json"], inputs)
        spellings = {"extended-length prefix": Path("\\\\?\\" + str(seq))}
        try:
            spellings["administrative share"] = Path(self.admin_share(seq))
        except unittest.SkipTest:
            pass
        for name, alias in spellings.items():                                    # another spelling of the very same folder
            with self.subTest(name):
                with self.assertRaisesRegex(S.InputError, "overwrite input files"):
                    S.check_no_input_overwrite(alias, ["frame_0000_seedA.exr"], inputs)
                S.check_no_input_overwrite(alias, ["report.json"], inputs)

    @unittest.skipUnless(ONNX["512"].exists(), NEED_512)
    def test_a_run_that_is_aborted_leaves_its_input_untouched(self):
        seq = write_sequence(self.tmp / "in", [synthetic()])
        before = {p.name: sha256(p) for p in seq.iterdir()}
        with self.assertRaises(S.InputError):                                    # a mismatching graph aborts the run: inputs untouched
            S.run(args_for(seq, seq), log=quiet)
        self.assertEqual(before, {p.name: sha256(p) for p in seq.iterdir()})

    def test_a_meta_json_that_is_not_a_json_object_is_a_clean_error(self):
        seq = write_sequence(self.tmp / "in", [synthetic()])
        for text, kind in (("[1, 2]", "list"), ("[]", "list"), ("5", "int"), ('"x"', "str"), ("null", "NoneType")):
            (seq / "meta.json").write_text(text)
            with self.subTest(text), self.assertRaisesRegex(S.InputError, f"not a valid meta.json.*JSON object.*found a JSON {kind}"):
                S.read_sequence(seq)
        (seq / "meta.json").write_text("{not json")
        with self.assertRaisesRegex(S.InputError, "not a valid meta.json"):
            S.read_sequence(seq)
        (seq / "meta.json").write_bytes(b"\xff\xfe\x00 not utf-8")
        with self.assertRaisesRegex(S.InputError, "not a valid meta.json"):
            S.read_sequence(seq)
        for name, meta in (("frames_rendered text", {"frames_rendered": "x"}), ("frames_rendered Infinity", {"frames_rendered": float("inf")}),
                           ("frames_rendered null", {"frames_rendered": None}), ("camera_world_to_view number", {"camera_world_to_view": 5}),
                           ("blender_frames number", {"blender_frames": 5}), ("blender_frames text", {"blender_frames": ["a"]})):
            with self.subTest(name), self.assertRaises(S.InputError):            # never a TypeError / OverflowError traceback
                S.read_sequence(write_sequence(self.tmp / "bad", [synthetic()], meta=meta))
        (seq / "meta.json").write_text("[1, 2]")
        done = subprocess.run([sys.executable, str(ROOT / "runtime" / "denoise_seq.py"), "--input", str(seq), "--output", str(self.tmp / "o")],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 1)
        self.assertIn("denoise_seq: error:", done.stderr)
        self.assertIn("not a valid meta.json", done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertFalse((self.tmp / "o").exists())

    def test_the_command_line_reports_input_errors_without_a_traceback(self):
        out = subprocess.run([sys.executable, str(ROOT / "runtime" / "denoise_seq.py"), "--input", str(self.tmp / "missing"), "--output",
                              str(self.tmp / "o")], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 1)
        self.assertIn("denoise_seq: error:", out.stderr)
        self.assertIn("is not a directory", out.stderr)
        self.assertNotIn("Traceback", out.stderr)
        defaults = S.parse_args(["--input", "a", "--output", "b"])
        self.assertTrue(defaults.save_exr and defaults.save_png and not defaults.save_compare and not defaults.spatial_only)
        self.assertEqual((defaults.sky_history, defaults.exposure, defaults.cut_frames), ("reset", "auto", []))
        flags = S.parse_args(["--input", "a", "--output", "b", "--no-save-exr", "--no-save-png", "--save-compare", "--spatial-only"])
        self.assertFalse(flags.save_exr or flags.save_png)
        self.assertEqual(S.resolve_onnx("720p"), ONNX["720p"])
        self.assertEqual(S.resolve_onnx(r"checkpoints\luminart_512_fp16.onnx").name, "luminart_512_fp16.onnx")


def yaml_dataset_dir():
    import yaml
    return (ROOT / yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]["dataset_dir"]).resolve()


# --------------------------------------------------------------------------- #
# sanitation (no GPU needed for the tensors; the engine checks are in TestDenoiseSeq)
# --------------------------------------------------------------------------- #
class TestSanitation(unittest.TestCase):
    def frame(self, h=8, w=8):
        return D.Frame(noisy=torch.ones(3, h, w), albedo=torch.full((3, h, w), 0.5), normal=torch.nn.functional.normalize(torch.ones(3, h, w), dim=0),
                       depth=torch.full((1, h, w), 0.2), flow=torch.zeros(2, h, w))

    def test_non_finite_values_are_replaced_and_counted_and_finite_extremes_are_clamped(self):
        f = self.frame()
        f.noisy[0, 0, 0], f.noisy[1, 1, 1], f.noisy[2, 2, 2] = float("nan"), float("inf"), -float("inf")
        f.noisy[0, 3, 3] = 1e33                                                  # finite, but beyond the demodulation's safe range
        f.albedo[0, 4, 4] = float("inf")
        f.normal[:, 5, 5] = float("nan")
        f.depth[0, 6, 6] = float("nan")
        f.flow[0, 7, 7], f.flow[1, 7, 7] = float("nan"), 1e9
        before = f.noisy.clone()
        out, stats = S.sanitize_frame(f)
        self.assertEqual(stats["nonfinite"], {"noisy": 3, "albedo": 1, "normal": 3, "depth": 1, "flow": 1})
        self.assertEqual(stats["clamped"], 2)                                    # the 1e33 radiance and the 1e9 motion
        for name in ("noisy", "albedo", "normal", "depth", "flow"):
            self.assertTrue(bool(torch.isfinite(getattr(out, name)).all()), name)
        self.assertEqual((float(out.noisy[0, 0, 0]), float(out.noisy[1, 1, 1]), float(out.noisy[2, 2, 2])), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(float(out.noisy[0, 3, 3]) / S.RADIANCE_MAX, 1.0, places=6)      # (1e30 is not exactly representable in float32)
        self.assertEqual(float(out.depth[0, 6, 6]), 1.0)                         # unknown depth = far
        self.assertEqual(float(out.flow[1, 7, 7]), S.FLOW_MAX)
        self.assertTrue(torch.equal(f.noisy.nan_to_num(nan=-1.0, posinf=-1.0, neginf=-1.0), before.nan_to_num(nan=-1.0, posinf=-1.0, neginf=-1.0)),
                        "the caller's tensors must not be modified")
        clean, stats = S.sanitize_frame(self.frame())                            # a clean frame passes through unchanged
        self.assertEqual((sum(stats["nonfinite"].values()), stats["clamped"]), (0, 0))
        self.assertTrue(torch.equal(clean.noisy, self.frame().noisy))

    def test_the_background_is_where_the_normal_vanishes_at_far_depth_and_only_its_motion_changes(self):
        f = self.frame()
        f.normal[:, :3] = 0.0
        f.depth[0, :3] = 1.0
        f.normal[:, 3, :] = 0.0                                                  # zero normal but a finite depth: not background
        f.flow[0] = 2.5
        sky = S.background_mask(f)
        self.assertEqual(int(sky.sum()), 3 * 8)
        out, n = S.reset_background_history(f)
        self.assertEqual(n, 24)
        self.assertTrue(bool((out.flow[:, :3] == S.FLOW_OUT).all()))
        self.assertTrue(torch.equal(out.flow[:, 3:], f.flow[:, 3:]))             # everything else keeps its motion
        for name in ("noisy", "albedo", "normal", "depth"):
            self.assertTrue(torch.equal(getattr(out, name), getattr(f, name)), name)
        self.assertEqual(float(f.flow[0, 0, 0]), 2.5, "the caller's frame must not be modified")


# --------------------------------------------------------------------------- #
# the stability guard's pure functions (v3.0.1), display_safe and the exporter's bytecode setting (no GPU, no checkpoints)
# --------------------------------------------------------------------------- #
class TestStabilityGuardUnits(unittest.TestCase):
    def test_the_ceiling_is_the_per_channel_window_maximum_and_never_below_the_floor(self):
        den = torch.full((1, 3, 24, 24), 1.001)
        noisy_log = torch.zeros(1, 3, 24, 24)                                    # an all-dark frame ...
        floor_log = math.log1p(D.CEILING_FLOOR / 1.001)
        dark = D.stability_ceiling(noisy_log, den)
        self.assertEqual(tuple(dark.shape), (1, 3, 24, 24))
        torch.testing.assert_close(dark, torch.full_like(dark, floor_log))      # ... has the floor everywhere: nothing at or below 100 radiance is ever touched
        noisy_log[0, 0, 12, 12] = math.log1p(500.0)                              # one bright red sample (irradiance 500, above the floor)
        c = D.stability_ceiling(noisy_log, den)
        for y, x in ((12, 12), (8, 8), (16, 16), (8, 16)):                       # inside its 9 x 9 window: that sample's own log value
            self.assertAlmostEqual(float(c[0, 0, y, x]), math.log1p(500.0), places=5, msg=(y, x))
        for y, x in ((7, 12), (12, 17), (3, 3), (20, 20)):                       # outside it, or in another channel: the floor
            self.assertAlmostEqual(float(c[0, 0, y, x]), floor_log, places=5, msg=(y, x))
        self.assertAlmostEqual(float(c[0, 1, 12, 12]), floor_log, places=5)
        self.assertAlmostEqual(float(c[0, 2, 12, 12]), floor_log, places=5)
        noisy_log[0, 0, 12, 12] = math.log1p(50.0)                               # a sample BELOW the floor does not lower the ceiling under it
        self.assertAlmostEqual(float(D.stability_ceiling(noisy_log, den)[0, 0, 12, 12]), floor_log, places=5)
        dark_albedo = torch.full((1, 3, 24, 24), 0.05 + 1e-3)                    # the floor is in RADIANCE: a dark surface has a higher log-irradiance floor
        self.assertAlmostEqual(float(D.stability_ceiling(torch.zeros(1, 3, 24, 24), dark_albedo)[0, 0, 0, 0]), math.log1p(D.CEILING_FLOOR / 0.051), places=4)
        emitter = torch.zeros(1, 3, 24, 24)                                      # a noise-free emitter of radiance 1e5: its ceiling is its own value, whatever the level
        emitter[:, :, 4:20, 4:20] = math.log1p(1e5 / 1.001)
        e = D.stability_ceiling(emitter, den)
        self.assertAlmostEqual(float(e[0, 1, 12, 12]), math.log1p(1e5 / 1.001), places=4)
        self.assertTrue(bool(torch.isfinite(e).all()))

    def test_non_finite_values_are_replaced_by_the_noisy_value_and_never_by_a_placeholder(self):
        out = torch.zeros(1, 3, 6, 6)
        out[0, 0, 0, 0], out[0, 1, 1, 1], out[0, 2, 2, 2], out[0, 0, 3, 3] = float("nan"), float("inf"), -float("inf"), 5.0
        noisy_log = torch.full((1, 3, 6, 6), 2.0)
        noisy_log[0, 0, 0, 0] = float("nan")                                     # the input is bad there as well: the fallback is then 0, still finite
        ceiling = torch.full((1, 3, 6, 6), 1.5)
        fixed, pixels, values = D.repair_output(out, noisy_log, ceiling)
        self.assertEqual((pixels, values), (3, 3))
        self.assertTrue(bool(torch.isfinite(fixed).all()))
        self.assertEqual(float(fixed[0, 0, 0, 0]), 0.0)                          # NaN output, NaN input: 0.0
        self.assertEqual(float(fixed[0, 1, 1, 1]), 1.5)                          # +Inf output: the noisy value 2.0 clamped to the ceiling
        self.assertEqual(float(fixed[0, 2, 2, 2]), 1.5)                          # -Inf output likewise
        self.assertEqual(float(fixed[0, 0, 3, 3]), 5.0)                          # a finite value is not touched here (the ceiling does that)
        self.assertLess(float(fixed.max()), 1e29)
        free, pixels, _ = D.repair_output(out, noisy_log)                        # no ceiling (spatial-only): the noisy value itself
        self.assertEqual((pixels, float(free[0, 1, 1, 1]), float(free[0, 2, 2, 2])), (3, 2.0, 2.0))
        huge = torch.full((1, 3, 2, 2), float("inf"))
        self.assertLessEqual(float(D.repair_output(huge, torch.full((1, 3, 2, 2), float("inf")))[0].max()), D.NO_CEILING)   # even an infinite input stays finite

    def test_display_safe_limits_what_the_metrics_see_and_says_when_it_did(self):
        ok = torch.rand(3, 8, 8) * 100
        shown, extreme = S.display_safe(ok)
        self.assertTrue(torch.equal(shown, ok) and not extreme)
        bad = ok.clone()
        bad[0, 0, 0], bad[1, 1, 1], bad[2, 2, 2], bad[0, 3, 3] = float("nan"), float("inf"), 3e38, -4.0
        shown, extreme = S.display_safe(bad)
        self.assertTrue(extreme)
        self.assertTrue(bool(torch.isfinite(shown).all()))
        self.assertEqual((float(shown[0, 0, 0]), float(shown[1, 1, 1]), float(shown[2, 2, 2]), float(shown[0, 3, 3])), (0.0, S.DISPLAY_RADIANCE_MAX, S.DISPLAY_RADIANCE_MAX, 0.0))
        import train as T                                                        # the premise: the display transform itself turns such a value into NaN
        self.assertTrue(bool(torch.isnan(T.display(torch.full((1, 3, 2, 2), 3e38), torch.ones(1, 1, 1, 1))).any()))
        self.assertTrue(bool(torch.isfinite(T.display(shown[None], torch.ones(1, 1, 1, 1))).all()))

    def test_the_exporter_stops_blenders_python_from_writing_bytecode_before_it_imports_the_repos_helpers(self):
        """Blender 5.x's embedded Python ignores PYTHONDONTWRITEBYTECODE (which the bridge sets), so the exporter has to say it itself, before data_gen is imported."""
        tree = ast.parse((ROOT / "scripts" / "blender_export_passes.py").read_text(encoding="utf-8"))
        flag = [n.lineno for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "sys.dont_write_bytecode" and ast.unparse(n.value) == "True"]
        helpers = [n.lineno for n in tree.body if isinstance(n, ast.Import) and any(a.name in ("generate_scenes", "render_sequence") for a in n.names)]
        self.assertEqual(len(flag), 1, "sys.dont_write_bytecode = True must be set once at the top level of scripts/blender_export_passes.py")
        self.assertTrue(helpers and flag[0] < min(helpers), (flag, helpers))


# --------------------------------------------------------------------------- #
# the run's policies: reset reasons, the exposure's lit test, the working space, the compare animation (no GPU, no checkpoints)
# --------------------------------------------------------------------------- #
class TestRunPolicies(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def compare_pngs(self, labels, size=(64, 32)):
        """Tiny compare_XXXX.png files; -> their names in the order given."""
        from PIL import Image
        for i, label in enumerate(labels):
            Image.new("RGB", size, (i * 30 % 256, 40, 90)).save(self.tmp / f"compare_{label:04d}.png")
        return [f"compare_{label:04d}.png" for label in labels]

    # ---- reset reasons ----
    def test_the_history_reset_reason_is_cut_camera_change_or_gap_and_the_first_frame_never_resets(self):
        labels = [1, 2, 4, 5, 6]                                                 # a gap before frame 4
        reason = lambda t, cuts=(), cams=(): S.reset_reason(t, labels, set(cuts), set(cams))      # noqa: E731
        self.assertEqual([reason(t) for t in range(5)], [None, None, "gap", None, None])
        self.assertEqual(reason(0, cuts=[0]), None)                              # a cut at the first frame changes nothing
        self.assertEqual(reason(1, cuts=[1]), "cut")
        self.assertEqual(reason(1, cuts=[1], cams=[2]), "camera_change")         # a cut at a frame where the bridge saw the camera switch
        self.assertEqual(reason(2, cuts=[2]), "cut")                             # an explicit cut at a gap keeps its own, more specific reason
        self.assertEqual(reason(2, cuts=[2], cams=[4]), "camera_change")
        self.assertEqual(reason(3, cams=[5]), None)                              # a camera frame that is not a cut does not reset by itself
        self.assertEqual(S.reset_reason(1, [5, 4], set(), set()), "gap")         # going backwards is not a successor either
        self.assertEqual(S.reset_reason(1, [-2, -1], set(), set()), None)        # negative Blender frames are numbers like any other
        self.assertEqual(S.camera_change_frames({"auto_cut_frames": [5, "7"]}), {5, 7})
        for junk in ({}, {"auto_cut_frames": None}, {"auto_cut_frames": "x"}, {"auto_cut_frames": [1, "a"]}, {"auto_cut_frames": 5}):
            self.assertEqual(S.camera_change_frames(junk), set(), junk)          # malformed hints are ignored, never fatal

    # ---- working space ----
    def test_the_working_space_is_passed_through_and_only_linear_rec709_is_accepted_silently(self):
        for value in ("Linear Rec.709", " linear rec.709 "):
            self.assertEqual(S.working_space_of({"working_space": value}), (value, None))
        self.assertEqual(S.working_space_of({}), (None, None))
        self.assertEqual(S.working_space_of({"working_space": None}), (None, None))
        for value in ("ACEScg", "Linear Rec.2020", "unknown", 7):
            name, warning = S.working_space_of({"working_space": value})
            self.assertEqual(name, str(value))
            self.assertIn("working space", warning)
            self.assertIn(str(value), warning)
            self.assertIn("nothing is converted", warning)

    # ---- the lit test of --exposure auto ----
    def test_the_lit_test_caps_every_pixel_so_one_firefly_cannot_make_a_black_frame_look_lit(self):
        black = torch.zeros(3, 512, 512)
        self.assertEqual(S.mean_luminance(black), 0.0)
        fire = black.clone()
        fire[:, 100, 100] = 1e6                                                  # one hot pixel
        plain_mean = float((fire * torch.tensor([0.2126, 0.7152, 0.0722]).view(3, 1, 1)).sum(0).mean())
        self.assertGreater(plain_mean, 3.0)                                      # premise: an uncapped mean WOULD call this frame lit (by 4 orders of magnitude)
        self.assertLess(S.mean_luminance(fire), S.LIT_LUMINANCE / 10)            # the capped one does not, with a wide margin
        negative = black.clone()
        negative[:, :10] = -5.0                                                  # negative input radiance is not light either
        self.assertEqual(S.mean_luminance(negative), 0.0)
        for level in (0.01, 0.18, 4.0):                                          # a dim, a mid-grey and a bright frame are all lit
            self.assertGreater(S.mean_luminance(torch.full((3, 512, 512), level)), S.LIT_LUMINANCE, level)
        self.assertEqual(S.LIT_LUMINANCE, 1e-4)                                  # the epsilon of train.exposure_from_reference's geometric mean
        import train as T
        self.assertEqual(S.LIT_LUMINANCE, T.exposure_from_reference.__defaults__[1])

    # ---- the MP4 ----
    def test_the_mp4_is_built_from_an_explicit_list_of_this_runs_frames(self):
        names = self.compare_pngs([1, 3, 4])                                     # this run's frames: a gap between 1 and 3
        self.compare_pngs([2, 99])                                               # stale compare_*.png of an earlier run: on disk, not in the list
        seen = {}

        def fake_run(cmd, **kwargs):
            listing = Path(cmd[cmd.index("-i") + 1])
            seen.update(cmd=cmd, kwargs=kwargs, text=listing.read_text(encoding="utf-8"))
            Path(cmd[-1]).write_bytes(b"mp4")                                    # what ffmpeg would write: the partial name, renamed afterwards
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with mock.patch.object(S.subprocess, "run", fake_run):
            self.assertIsNone(S.encode_mp4("ffmpeg", self.tmp, names, 24.0))
        cmd, text = seen["cmd"], seen["text"]
        self.assertEqual(cmd[:2], ["ffmpeg", "-y"])
        self.assertEqual((cmd[cmd.index("-f") + 1], cmd[cmd.index("-frames:v") + 1], cmd[cmd.index("-r") + 1]), ("concat", "3", "24"))
        self.assertEqual((cmd[cmd.index("-c:v") + 1], cmd[cmd.index("-pix_fmt") + 1]), ("libx264", "yuv420p"))
        self.assertEqual(text.splitlines()[0], "ffconcat version 1.0")
        files = [line for line in text.splitlines() if line.startswith("file ")]
        self.assertEqual(files, ["file 'compare_0001.png'", "file 'compare_0003.png'", "file 'compare_0004.png'", "file 'compare_0004.png'"])  # in order, last one twice
        self.assertEqual(text.count("duration 0.041666667"), 3)                  # 1 / fps for each frame
        self.assertNotIn("compare_0002", text)
        self.assertNotIn("compare_0099", text)
        self.assertEqual((seen["kwargs"].get("encoding"), seen["kwargs"].get("errors")), ("utf-8", "replace"))
        self.assertEqual((self.tmp / "compare.mp4").read_bytes(), b"mp4")
        self.assertEqual(sorted(p.name for p in self.tmp.glob("compare*") if not p.name.startswith("compare_0")), ["compare.mp4"])   # list + partial file gone
        self.assertTrue((self.tmp / "compare_0099.png").is_file(), "stale files are left alone, not deleted")
        # names with special characters stay one token: no drive letters or backslashes are ever written, a quote is escaped
        quoted = S.concat_list(["it's.png", "a b.png"], 25.0).splitlines()
        self.assertEqual((quoted[1], quoted[5]), ("file 'it'\\''s.png'", "file 'a b.png'"))
        self.assertEqual(quoted[2], "duration 0.040000000")
        # ffmpeg failing, missing or hanging is reported as text, and leaves neither the list nor a partial video behind
        for run, expected in ((lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "Unknown encoder 'libx264'"), "Unknown encoder"),
                              (lambda cmd, **k: subprocess.CompletedProcess(cmd, 3, "", ""), "exited with 3"),
                              (mock.Mock(side_effect=FileNotFoundError("ffmpeg")), "FileNotFoundError"),
                              (mock.Mock(side_effect=subprocess.TimeoutExpired("ffmpeg", 600)), "TimeoutExpired")):
            (self.tmp / "compare.mp4").unlink(missing_ok=True)
            with mock.patch.object(S.subprocess, "run", run):
                self.assertIn(expected, S.encode_mp4("ffmpeg", self.tmp, names, 24.0))
            self.assertEqual([p.name for p in self.tmp.glob("compare*") if not p.name.startswith("compare_0")], [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg on PATH for a live MP4 encode")
    def test_live_mp4_decodes_every_listed_frame_in_order(self):
        names = self.compare_pngs([8, 5, 6], size=(63, 31))
        self.compare_pngs([7, 99], size=(63, 31))
        ffmpeg = shutil.which("ffmpeg")
        self.assertEqual(S.write_compare_animation(self.tmp, names, 24.0, ffmpeg=ffmpeg), ("compare.mp4", []))
        decoded = subprocess.run([ffmpeg, "-v", "error", "-xerror", "-i", str(self.tmp / "compare.mp4"),
                                  "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                                 capture_output=True, timeout=30)
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        self.assertEqual(len(decoded.stdout), 3 * 32 * 64 * 3)
        frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape((3, 32, 64, 3))
        np.testing.assert_allclose(frames[:, 16, 32, 0], [0, 30, 60], atol=4)

    def test_ffmpeg_output_with_undecodable_bytes_is_reported_instead_of_raised(self):
        names = self.compare_pngs([0, 1])
        real_run = subprocess.run
        code = "import sys; sys.stderr.buffer.write(b'Error: \\x81\\x8d\\x8f\\x90 bad bytes'); sys.exit(1)"   # bytes the Windows ANSI code page cannot decode

        def child(cmd, **kwargs):
            return real_run([sys.executable, "-c", code], **kwargs)              # the tool's own capture / decoding options, a failing child
        with mock.patch.object(S.subprocess, "run", child):
            error = S.encode_mp4("ffmpeg", self.tmp, names, 24.0)
        self.assertIn("bad bytes", error)

    def test_a_failing_ffmpeg_falls_back_to_the_gif_and_stale_frames_are_never_included(self):
        from PIL import Image
        names = self.compare_pngs([5, 6, 8])
        self.compare_pngs([7, 99])                                               # stale frames of an earlier run
        messages = []
        with mock.patch.object(S, "encode_mp4", return_value="Unknown encoder 'libx264'") as encode:
            compare, notes = S.write_compare_animation(self.tmp, names, 24.0, ffmpeg="ffmpeg", log=messages.append)
        encode.assert_called_once_with("ffmpeg", self.tmp, names, 24.0)
        self.assertEqual(compare, "compare.gif")
        with Image.open(self.tmp / "compare.gif") as gif:
            self.assertEqual((gif.n_frames, gif.size), (3, (64, 32)))            # this run's three frames, not the five on disk
        self.assertTrue(any(m.startswith("warning: ffmpeg failed") and "compare.gif" in m for m in messages), messages)
        self.assertTrue(any("ffmpeg failed" in n and "compare.gif written instead" in n for n in notes), notes)
        self.assertFalse((self.tmp / "compare.mp4").exists())
        with mock.patch.object(S, "encode_mp4", return_value=None):              # ffmpeg working: the MP4 and no GIF
            (self.tmp / "compare.gif").unlink()
            self.assertEqual(S.write_compare_animation(self.tmp, names, 24.0, ffmpeg="ffmpeg", log=messages.append), ("compare.mp4", []))
            self.assertFalse((self.tmp / "compare.gif").exists())

    def test_without_ffmpeg_a_gif_is_written_and_a_long_sequence_gets_no_animation(self):
        from PIL import Image
        names = self.compare_pngs([0, 1])
        self.assertEqual(S.write_compare_animation(self.tmp, names, 12.0, ffmpeg=None), ("compare.gif", []))
        with Image.open(self.tmp / "compare.gif") as gif:
            self.assertEqual(gif.n_frames, 2)
            self.assertAlmostEqual(gif.info["duration"], 1000 / 12, delta=10)    # 12 fps (a GIF counts in 10 ms steps)
        many = self.compare_pngs(range(S.GIF_MAX_FRAMES + 1), size=(8, 8))
        (self.tmp / "compare.gif").unlink()
        compare, notes = S.write_compare_animation(self.tmp, many, 24.0, ffmpeg=None)
        self.assertIsNone(compare)
        self.assertTrue(any("no ffmpeg on PATH and more than 120 frames" in n for n in notes), notes)
        with mock.patch.object(S, "encode_mp4", return_value="boom"):
            compare, notes = S.write_compare_animation(self.tmp, many, 24.0, ffmpeg="ffmpeg", log=quiet)
        self.assertIsNone(compare)
        self.assertTrue(any("ffmpeg failed (boom) and more than 120 frames" in n for n in notes), notes)
        self.assertFalse((self.tmp / "compare.gif").exists())


# --------------------------------------------------------------------------- #
# the standalone denoiser on the real engine
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_GPU, NEED_GPU)
class TestDenoiseSeq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = D.DenoiserEngine()
        cls.engine.vram.attempts = 1  # no PowerShell counter sample per report (the end-to-end test checks the per-process figure)

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        torch.cuda.empty_cache()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_seq(self, seq, out, *extra):
        return S.run(args_for(seq, out, *extra), engine=self.engine, log=quiet)

    def fresh_frames(self, seq_dir, indices, sky=True, raw=False):
        """What a fresh engine produces for these input frames (the same loader and sanitation as the tool): float32 [H, W, 3] arrays, clamped to
        >= 0 like the written EXRs unless `raw`."""
        meta = json.loads((Path(seq_dir) / "meta.json").read_text())
        out = []
        self.engine.set_temporal(True)
        self.engine.reset_history()
        for t in indices:
            frame, _ = S.sanitize_frame(D.load_frame(seq_dir, meta, t, with_ref=False))
            if sky:
                frame, _ = S.reset_background_history(frame)
            linear = self.engine.denoise(frame).linear.permute(1, 2, 0).cpu().numpy()
            out.append(linear if raw else np.maximum(linear, 0.0))
        return out

    def test_a_single_frame_takes_the_spatial_frame_zero_path_with_no_history_and_no_mask(self):
        seq = copy_real(self.tmp / "in", [0])
        rep = self.run_seq(seq, self.tmp / "out")
        self.assertEqual(rep["mode"], "single frame (no history)")
        self.assertEqual((rep["frames"], rep["frames_using_history"], rep["history_resets"]), (1, [], []))
        want = self.fresh_frames(seq, [0])[0]
        np.testing.assert_allclose(read_exr(self.tmp / "out" / "denoised_0000.exr"), want, rtol=1e-3, atol=1e-3)
        meta = json.loads((seq / "meta.json").read_text())
        frame = D.load_frame(seq, meta, 0, with_ref=False)
        self.engine.reset_history()
        res = self.engine.denoise(frame)                                         # the engine's own record: history = the noisy input, mask 0
        self.assertEqual((res.history_used, res.history_reset), (False, "start"))
        self.assertEqual(float(res.mask.abs().max()), 0.0)

    def test_sequences_longer_than_the_eight_frame_training_window_run_with_history_throughout(self):
        seq = copy_real(self.tmp / "in", range(12), labels=range(1, 13))
        rep = self.run_seq(seq, self.tmp / "out")
        self.assertEqual((rep["frames"], rep["frame_numbers"]), (12, list(range(1, 13))))
        self.assertEqual(rep["frames_using_history"], list(range(2, 13)))        # every frame after the first one reprojects its predecessor
        self.assertEqual(rep["history_resets"], [])
        self.assertEqual(rep["nan_inf"]["nonfinite_values_in_written_exr"], 0)
        previous = None
        for label in range(1, 13):
            arr = read_exr(self.tmp / "out" / f"denoised_{label:04d}.exr")
            self.assertEqual((arr.shape, arr.dtype), ((512, 512, 3), np.float32))
            self.assertTrue(bool(np.isfinite(arr).all()), label)
            self.assertGreater(float(arr.mean()), 0.0)
            previous = arr
        self.assertIsNotNone(previous)

    def test_a_cut_frame_resets_the_history_exactly_like_a_fresh_start(self):
        full = copy_real(self.tmp / "full", range(6))
        tail = copy_real(self.tmp / "tail", range(3, 6))
        rep = self.run_seq(full, self.tmp / "cut", "--cut-frames", 3)
        self.run_seq(tail, self.tmp / "fresh")
        self.run_seq(full, self.tmp / "nocut")
        self.assertEqual(rep["history_resets"], [{"frame": 3, "reason": "cut"}])
        self.assertEqual(rep["frames_using_history"], [1, 2, 4, 5])               # frame 3 starts over
        self.assertEqual(rep["cut_frames"], {"frame_numbers": [3], "file_indices": [3]})
        for k in range(3):                                                       # frames 3, 4, 5 of the cut run = a fresh engine on 3, 4, 5
            np.testing.assert_allclose(read_exr(self.tmp / "cut" / f"denoised_{3 + k:04d}.exr"),
                                       read_exr(self.tmp / "fresh" / f"denoised_{k:04d}.exr"), rtol=1e-3, atol=1e-3, err_msg=f"frame {3 + k}")
        # without the cut the history does change frame 3, so the equality above really tests the reset
        self.assertGreater(float(np.abs(read_exr(self.tmp / "nocut" / "denoised_0003.exr") - read_exr(self.tmp / "fresh" / "denoised_0000.exr")).max()), 1e-2)

    def test_cut_frames_use_blender_frame_numbers_when_meta_has_them(self):
        seq = copy_real(self.tmp / "in", range(4), labels=[101, 102, 103, 104])
        rep = self.run_seq(seq, self.tmp / "out", "--cut-frames", "103")
        self.assertEqual(rep["history_resets"], [{"frame": 103, "reason": "cut"}])
        self.assertEqual(rep["cut_frames"], {"frame_numbers": [103], "file_indices": [2]})
        self.assertEqual(rep["frames_using_history"], [102, 104])
        self.assertEqual(sorted(p.name for p in (self.tmp / "out").glob("denoised_*.exr")), [f"denoised_{n:04d}.exr" for n in (101, 102, 103, 104)])
        with self.assertRaisesRegex(S.InputError, "not frames of this sequence"):
            self.run_seq(seq, self.tmp / "out2", "--cut-frames", "3")            # a file index is not a frame number here

    def test_spatial_only_matches_an_engine_without_history(self):
        seq = copy_real(self.tmp / "in", range(3))
        rep = self.run_seq(seq, self.tmp / "out", "--spatial-only")
        self.assertEqual((rep["mode"], rep["frames_using_history"]), ("spatial-only", []))
        meta = json.loads((seq / "meta.json").read_text())
        self.engine.set_temporal(False)
        for t in range(3):
            frame, _ = S.sanitize_frame(D.load_frame(seq, meta, t, with_ref=False))
            want = np.maximum(self.engine.denoise(frame).linear.permute(1, 2, 0).cpu().numpy(), 0.0)    # the EXR is clamped at 0
            np.testing.assert_allclose(read_exr(self.tmp / "out" / f"denoised_{t:04d}.exr"), want, rtol=1e-3, atol=1e-3)
        self.engine.set_temporal(True)

    def test_black_albedo_emissive_fireflies_sky_zero_motion_and_non_finite_pixels_give_finite_outputs(self):
        a = load_exr(SEQ19 / "frame_0000_seedA.exr")
        b = load_exr(SEQ19 / "frame_0001_seedA.exr")
        frames = []
        for src in (a, b):
            frames.append(dict(noisy=src["noisy"].copy(), albedo=src["albedo"].copy(), normal=src["normal"].copy(), depth=src["depth"][..., 0].copy(),
                               vector=src["vector"].copy()))
        f = frames[0]
        f["albedo"][100:140, 100:140] = 0.0                                      # a pure-black matte patch ...
        f["noisy"][100:140, 100:140] = 0.0
        f["albedo"][200:240, 300:380] = 0.0                                      # ... a bright emissive panel (no albedo, radiance 50) ...
        f["noisy"][200:240, 300:380] = 50.0
        f["noisy"][300, 100] = 1e7                                               # ... a firefly ...
        f["noisy"][0:60, :] = (0.7, 0.9, 1.2)                                    # ... the sky: far depth, no normal, no albedo, no motion
        f["depth"][0:60, :], f["normal"][0:60, :], f["albedo"][0:60, :], f["vector"][0:60, :] = 1e10, 0.0, 0.0, 0.0
        f["noisy"][400, 400, 0], f["noisy"][401, 400, 1] = np.nan, np.inf        # ... and corrupt values of every kind
        f["albedo"][410, 410, 0] = np.inf
        f["normal"][420, 420, :] = np.nan
        f["vector"][430, 430, :2] = np.nan
        f["depth"][440, 440] = np.nan
        frames[1]["vector"][:] = 0.0                                             # missing (all-zero) motion vectors on the next frame as well
        seq = write_sequence(self.tmp / "in", frames, meta={"camera_world_to_view": json.loads((SEQ19 / "meta.json").read_text())["camera_world_to_view"][:2]})
        rep = self.run_seq(seq, self.tmp / "out")
        nan_inf = rep["nan_inf"]
        self.assertGreaterEqual(nan_inf["input_values_replaced"]["noisy"], 2)
        self.assertGreaterEqual(nan_inf["input_values_replaced"]["albedo"], 1)
        self.assertGreaterEqual(nan_inf["input_values_replaced"]["normal"], 3)
        self.assertGreaterEqual(nan_inf["input_values_replaced"]["flow"], 2)
        self.assertGreaterEqual(nan_inf["input_values_replaced"]["depth"], 1)
        self.assertEqual((nan_inf["nonfinite_values_in_written_exr"], nan_inf["network_output_values_replaced"]), (0, 0))
        self.assertGreater(rep["background_pixels_without_history"], 60 * 512)
        out0, out1 = read_exr(self.tmp / "out" / "denoised_0000.exr"), read_exr(self.tmp / "out" / "denoised_0001.exr")
        for out in (out0, out1):
            self.assertTrue(bool(np.isfinite(out).all()))
        self.assertEqual(float(out0.min() >= 0.0), 1.0, "the written linear EXR never holds a negative radiance")
        self.assertEqual(int((out0[100:140, 100:140] < 0).sum()) + int((out1 < 0).sum()), 0)       # not in the black patch, not in the next frame
        self.assertLess(float(out0[110:130, 110:130].mean()), 0.5)               # black stays dark
        self.assertTrue(0.5 * 50.0 < float(out0[210:230, 320:360].mean()) < 3.0 * 50.0, out0[210:230, 320:360].mean())     # emission stays emissive
        self.assertLess(float(out0[300, 100].max()), 1e5)                        # the firefly is suppressed, not spread
        self.assertTrue(0.3 < float(out0[10:50, :].mean()) < 5.0)                # the sky stays sky
        self.assertEqual(sorted(rep["nan_inf"]["input_values_replaced"]), ["albedo", "depth", "flow", "noisy", "normal"])

    def test_background_pixels_never_reproject_their_history_by_default(self):
        meta = json.loads((SEQ19 / "meta.json").read_text())
        f0, f1 = (D.load_frame(SEQ19, meta, t, with_ref=False) for t in (0, 1))
        for f in (f0, f1):                                                       # a sky band at the top of both frames
            f.depth[0, :80], f.normal[:, :80], f.albedo[:, :80], f.flow[:, :80] = 1.0, 0.0, 0.0, 0.0
        self.engine.reset_history()
        self.engine.denoise(f0)
        kept = self.engine.denoise(f1)
        self.engine.reset_history()
        self.engine.denoise(f0)
        reset = self.engine.denoise(S.reset_background_history(f1)[0])
        self.assertGreater(float(kept.mask[0, 5:70].mean()), 0.5)                # with the plain engine the sky trusts its (zero-motion) history
        self.assertEqual(float(reset.mask[0, 5:70].max()), 0.0)                  # reset: mask 0, spatial denoising
        self.assertGreater(float(reset.mask[0, 150:].mean()), 0.2)               # geometry below keeps its history
        self.assertTrue(bool(torch.isfinite(reset.linear).all()))
        rep = self.run_seq(write_sequence(self.tmp / "keep", [dict(noisy=np.ones((512, 512, 3), np.float32), albedo=np.zeros((512, 512, 3), np.float32),
                                                                   normal=np.zeros((512, 512, 3), np.float32), depth=np.full((512, 512), 1e10, np.float32),
                                                                   vector=np.zeros((512, 512, 4), np.float32))] * 2), self.tmp / "o", "--sky-history", "keep")
        self.assertEqual((rep["sky_history"], rep["background_pixels_without_history"], rep["frames_using_history"]), ("keep", 0, [1]))

    def test_exr_png_and_report_json_outputs_are_complete_and_consistent(self):
        seq = copy_real(self.tmp / "in", range(3), refs=True)
        with mock.patch.object(S.shutil, "which", return_value=None):           # no ffmpeg: the Pillow GIF path
            rep = self.run_seq(seq, self.tmp / "out", "--save-compare")
        out = self.tmp / "out"
        from PIL import Image
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(
            [f"denoised_{i:04d}.{e}" for i in range(3) for e in ("exr", "png")] + [f"compare_{i:04d}.png" for i in range(3)] + ["compare.gif", "report.json"]))
        for i in range(3):
            arr = read_exr(out / f"denoised_{i:04d}.exr")
            self.assertEqual((arr.shape, arr.dtype, bool(np.isfinite(arr).all())), ((512, 512, 3), np.float32, True))
            with Image.open(out / f"denoised_{i:04d}.png") as png:
                self.assertEqual((png.size, png.mode), ((512, 512), "RGB"))
            with Image.open(out / f"compare_{i:04d}.png") as compare:
                self.assertEqual(compare.size, (1024, 512 + 24))
        with Image.open(out / "compare.gif") as gif:
            self.assertEqual((gif.n_frames, gif.size[0]), (3, 960))              # downscaled to the GIF width limit
        disk = json.loads((out / "report.json").read_text())
        self.assertEqual(disk["frames"], 3)
        self.assertEqual(disk["resolution"], {"width": 512, "height": 512})
        self.assertEqual(disk["input_dir"], str(seq))
        self.assertEqual(disk["output_dir"], str(out.resolve()))
        self.assertEqual(disk["graph"]["name"], "luminart_512_fp16.onnx")
        self.assertEqual(disk["graph"]["sha256"], sha256(ONNX["512"]))
        self.assertIn("luminart.checkpoint", disk["graph"]["metadata"])          # which checkpoint the graph was exported from
        self.assertEqual((disk["graph"]["height"], disk["graph"]["width"], disk["precision"]), (512, 512, "FP16"))
        self.assertEqual(disk["execution_provider"], "CUDAExecutionProvider")
        timing = disk["timing_ms"]["engine_total_per_frame"]
        self.assertTrue(0 < timing["median"] <= timing["p95"] <= timing["max"] and timing["n"] == 3)
        self.assertGreater(disk["timing_ms"]["engine_fps_mean"], 1.0)
        self.assertGreater(disk["vram_gb"]["device_total_gb"], 5.0)
        self.assertEqual(disk["nan_inf"]["nonfinite_values_in_written_exr"], 0)
        self.assertEqual(disk["outputs"]["files_written"], {"exr": 3, "png": 3, "compare": 3})
        self.assertEqual(disk["outputs"]["compare_animation"], "compare.gif")
        self.assertEqual(disk["exposure"]["mode"], "auto")
        m = disk["metrics"]                                                       # references present: PSNR / SSIM of the validation protocol
        self.assertEqual(m["frames_scored"], 3)
        self.assertGreater(m["denoised"]["psnr"], m["noisy"]["psnr"] + 5.0)
        self.assertGreater(m["denoised"]["ssim"], m["noisy"]["ssim"] + 0.2)
        self.assertEqual(len(m["per_frame"]), 3)
        self.assertEqual(rep["metrics"]["frames_scored"], 3)
        self.assertEqual(json.loads((out / "report.json").read_text())["frame_numbers"], [0, 1, 2])

    def test_no_outputs_requested_still_writes_the_report_and_a_manual_exposure_is_used(self):
        seq = copy_real(self.tmp / "in", [2])
        rep = self.run_seq(seq, self.tmp / "out", "--no-save-exr", "--no-save-png", "--exposure", "0.5")
        self.assertEqual([p.name for p in (self.tmp / "out").iterdir()], ["report.json"])
        self.assertEqual((rep["exposure"]["mode"], rep["exposure"]["value"]), ("manual", 0.5))
        rep2 = self.run_seq(seq, self.tmp / "out2", "--no-save-exr", "--exposure", "2.0")
        from PIL import Image
        with Image.open(self.tmp / "out2" / "denoised_0000.png") as im:
            brighter = np.asarray(im).astype(np.float32)
        self.run_seq(seq, self.tmp / "out3", "--no-save-exr", "--exposure", "0.25")
        with Image.open(self.tmp / "out3" / "denoised_0000.png") as im:
            darker = np.asarray(im).astype(np.float32)
        self.assertGreater(float(brighter.mean()), float(darker.mean()) + 5.0)   # the multiplier really scales the PNG
        self.assertEqual(rep2["exposure"]["value"], 2.0)

    def test_a_non_finite_network_output_is_replaced_and_drops_the_history(self):
        """The last line of defence in this tool: a result that reaches it non-finite anyway (the engine's own guard is bypassed here by editing the
        result after the fact) is still never written, never replaced by a placeholder, and drops the history."""
        seq = copy_real(self.tmp / "in", range(4))
        real_denoise = self.engine.denoise

        def poisoned(frame):
            res = real_denoise(frame)
            if frame.index == 1:
                res.linear[:, 10:20, 10:20] = float("nan")
                res.linear[:, 30, 30] = float("inf")
                res.log[:, 5, 5] = float("nan")
            return res
        with mock.patch.object(self.engine, "denoise", poisoned):
            rep = self.run_seq(seq, self.tmp / "out")
        self.assertGreater(rep["nan_inf"]["network_output_values_replaced"], 300)
        self.assertEqual(rep["nan_inf"]["nonfinite_values_in_written_exr"], 0)
        self.assertIn({"frame": 1, "reason": "nonfinite_reset", "after_this_frame": True}, rep["history_resets"])
        self.assertEqual(rep["frames_using_history"], [1, 3])                    # frame 1 had history; frame 2 restarts (it was dropped); frame 3 uses frame 2
        for i in range(4):
            arr = read_exr(self.tmp / "out" / f"denoised_{i:04d}.exr")
            self.assertTrue(bool(np.isfinite(arr).all()) and float(arr.max()) < 1e29, i)   # finite, and never the old 1e30 placeholder
        self.assertTrue(any("non-finite output" in n for n in rep["notes"]))
        self.assertEqual(rep["status"], "warning")

    def test_a_non_finite_network_output_is_counted_warned_and_never_written(self):
        """The same, from the real engine: the ORT output buffer is poisoned after the real run of the second frame, so it is the engine's guard that acts."""
        seq = copy_real(self.tmp / "in", range(4), labels=range(1, 5))
        real, calls = self.engine._run, {"n": 0}

        def run():
            real()
            if calls["n"] == 1:
                self.engine._y[0, :, 10:20, 10:20] = float("nan")
                self.engine._y[0, 1, 30, 30] = float("inf")
            calls["n"] += 1
        messages = []
        with mock.patch.object(self.engine, "_run", run):
            rep = S.run(args_for(seq, self.tmp / "out"), engine=self.engine, log=messages.append)
        st = rep["stability"]
        self.assertEqual(rep["status"], "warning")
        self.assertEqual((st["nonfinite_network_replaced"], rep["nan_inf"]["network_output_values_replaced"]), (101, 301))   # 100 pixels x 3 channels + 1 value
        self.assertEqual(st["history_resets"], {"cut": 0, "camera_change": 0, "gap": 0, "nonfinite_reset": 1, "runaway_reset": 0})
        self.assertIn({"frame": 2, "reason": "nonfinite_reset", "after_this_frame": True}, rep["history_resets"])
        self.assertEqual(rep["frames_using_history"], [2, 4])                    # frame 2 had history; frame 3 restarts (it was dropped); frame 4 uses frame 3
        self.assertEqual((st["nonfinite_written_exr"], rep["nan_inf"]["nonfinite_values_in_written_exr"]), (0, 0))
        for n in range(1, 5):
            arr = read_exr(self.tmp / "out" / f"denoised_{n:04d}.exr")
            self.assertTrue(bool(np.isfinite(arr).all()) and float(arr.max()) < 1e29, n)   # finite, and never the old 1e30 placeholder
        self.assertLess(st["max_written_radiance"], 1e29)
        self.assertTrue(any("non-finite" in w for w in rep["warnings"]), rep["warnings"])
        self.assertTrue(any(m.startswith("WARNING:") and "non-finite" in m for m in messages), messages)
        self.assertTrue(any(m.startswith("done:") and "status: warning" in m for m in messages), messages)
        self.assertTrue(any("history reset after frame 2: nonfinite_reset" in m for m in messages), messages)

    def test_report_json_counts_what_the_guard_saw_and_a_healthy_run_is_status_ok(self):
        seq = copy_real(self.tmp / "in", range(12), labels=range(1, 13))
        rep = self.run_seq(seq, self.tmp / "out", "--cut-frames", "7")
        st = rep["stability"]
        self.assertEqual((rep["status"], rep["warnings"]), ("ok", []))
        self.assertEqual((st["nonfinite_input_replaced"], st["nonfinite_network_replaced"], st["runaway_clamped_pixels"], st["runaway_frames"], st["nonfinite_written_exr"]),
                         (0, 0, 0, [], 0))
        self.assertEqual(st["history_resets"], {"cut": 1, "camera_change": 0, "gap": 0, "nonfinite_reset": 0, "runaway_reset": 0})
        self.assertEqual(rep["history_resets"], [{"frame": 7, "reason": "cut"}])
        guard = st["guard"]
        self.assertEqual((guard["enabled"], guard["ceiling_window_px"], guard["ceiling_floor_radiance"], guard["runaway_ratio"]),
                         (True, D.CEILING_WINDOW, D.CEILING_FLOOR, D.RUNAWAY_RATIO))
        written = max(float(read_exr(self.tmp / "out" / f"denoised_{n:04d}.exr").max()) for n in range(1, 13))
        self.assertEqual(st["max_written_radiance"], written)
        self.assertEqual(st["min_raw_radiance"], rep["linear_output"]["raw_min_radiance"])
        self.assertTrue(0 <= st["ceiling_limited_frames"] <= 12 and st["ceiling_limited_pixels"] >= st["ceiling_limited_frames"])
        self.assertEqual(rep["nan_inf"]["nonfinite_values_in_written_exr"], 0)    # the legacy keys stay
        off = D.DenoiserEngine(stability_guard=False)                             # an engine without the guard is reported, never silently accepted
        try:
            rep_off = S.run(args_for(copy_real(self.tmp / "in2", range(2)), self.tmp / "out2"), engine=off, log=quiet)
        finally:
            del off
        self.assertEqual(rep_off["status"], "warning")
        self.assertFalse(rep_off["stability"]["guard"]["enabled"])
        self.assertTrue(any("stability guard is switched off" in w for w in rep_off["warnings"]), rep_off["warnings"])

    def test_one_extreme_frame_cannot_turn_the_metrics_into_nan_and_is_flagged(self):
        """v3.0.0 wrote 1e30 for +Inf; displayed, that overflows float32 inside the ACES polynomial, and one such pixel made the whole-run PSNR 'nan dB'."""
        seq = copy_real(self.tmp / "in", range(3), refs=True)
        real_denoise = self.engine.denoise

        def wild(frame):
            res = real_denoise(frame)
            if frame.index == 1:
                res.linear[:, 40:44, 40:44] = 1e30
                res.linear[:, 50, 50] = 3e38
            return res
        messages = []
        with mock.patch.object(self.engine, "denoise", wild):
            rep = S.run(args_for(seq, self.tmp / "out"), engine=self.engine, log=messages.append)
        m = rep["metrics"]
        self.assertTrue(all(math.isfinite(v) for v in (m["denoised"]["psnr"], m["denoised"]["ssim"], m["noisy"]["psnr"], m["noisy"]["ssim"])), m)
        self.assertTrue(all(math.isfinite(r["denoised"]["psnr"]) and math.isfinite(r["denoised"]["ssim"]) for r in m["per_frame"]), m["per_frame"])
        self.assertEqual([r["frame"] for r in m["per_frame"] if r.get("extreme_values")], [1])      # the bad frame is named, not hidden
        self.assertEqual(rep["status"], "warning")
        self.assertTrue(any("frame(s) [1]" in w and "limited for the metrics" in w for w in rep["warnings"]), rep["warnings"])
        self.assertTrue(any(x.startswith("metrics vs") and "FLAGGED frame(s) [1]" in x for x in messages), messages)
        self.assertGreater(m["denoised"]["psnr"], m["noisy"]["psnr"] + 5.0)
        shown = load_png(self.tmp / "out" / "denoised_0001.png")
        self.assertEqual(int(shown[40:44, 40:44].min()), 255, "an extreme pixel shows as white, not as the black a NaN becomes")

    def test_references_that_do_not_belong_to_their_frame_are_not_scored(self):
        seq = copy_real(self.tmp / "in", range(2), refs=True)
        shutil.copyfile(SEQ19 / "frame_0005_ref.exr", seq / "frame_0001_ref.exr")   # another frame's reference (a different camera)
        rep = self.run_seq(seq, self.tmp / "out")
        self.assertEqual(rep["metrics"]["frames_scored"], 1)
        self.assertTrue(any("does not align" in n for n in rep["notes"]), rep["notes"])

    # ---- M2: negative radiance ----
    def test_the_linear_exr_is_clamped_to_zero_and_the_raw_negative_radiance_is_reported(self):
        frames, rotations = real_frames([0, 1])
        frames[0]["noisy"][:] = 0.0                                              # a black input: the remodulated output dips below zero in 3.6 % of the values
        seq = write_sequence(self.tmp / "in", frames, meta={"camera_world_to_view": rotations})
        rep = self.run_seq(seq, self.tmp / "out", "--exposure", "1.0")
        raw = self.fresh_frames(seq, [0, 1], raw=True)                           # what the engine itself produces, unclamped
        want_negative, want_min = sum(int((r < 0).sum()) for r in raw), min(float(r.min()) for r in raw)
        self.assertGreater(want_negative, 10000)                                 # premise: there really are negative values to clamp
        lo = rep["linear_output"]
        self.assertTrue(lo["clamped_to_zero"])
        self.assertGreaterEqual(lo["frames_with_negative_values"], 1)
        self.assertAlmostEqual(lo["raw_negative_values"] / want_negative, 1.0, delta=0.005)
        self.assertAlmostEqual(lo["raw_min_radiance"], want_min, delta=1e-3)
        self.assertLess(lo["raw_min_radiance"], -0.05)
        self.assertIn("clamped to >= 0", rep["outputs"]["formats"]["exr"])
        for i in range(2):
            arr = read_exr(self.tmp / "out" / f"denoised_{i:04d}.exr")
            self.assertEqual((int((arr < 0).sum()), float(arr.min())), (0, 0.0), f"frame {i}")
            np.testing.assert_allclose(arr, np.maximum(raw[i], 0.0), rtol=1e-3, atol=1e-3)   # the clamp, and nothing else, differs from the engine
            shown = load_png(self.tmp / "out" / f"denoised_{i:04d}.png")
            self.assertLessEqual(max_diff(shown, display_u8(raw[i], 1.0)), 1)    # the PNG is what the RAW output displays as: display() clamps at 0 too
        clean = self.run_seq(copy_real(self.tmp / "clean", [2]), self.tmp / "o2")["linear_output"]   # a real frame: the report is complete and consistent
        self.assertEqual((clean["raw_negative_values"] > 0, clean["frames_with_negative_values"] > 0, clean["raw_min_radiance"] < 0.0),
                         (clean["raw_negative_values"] > 0,) * 3)

    # ---- M3: the exposure of --exposure auto ----
    def test_a_black_first_frame_does_not_key_the_exposure_and_its_png_follows_with_the_locked_one(self):
        import train as T
        frames, rotations = real_frames([0, 1, 2, 3])
        frames[0]["noisy"][:] = 0.0                                              # a fade-in: a black first frame, then the shot
        seq = write_sequence(self.tmp / "in", frames, meta={"camera_world_to_view": rotations})
        with mock.patch.object(S.shutil, "which", return_value=None):
            rep = self.run_seq(seq, self.tmp / "out", "--save-compare")
        out, ex = self.tmp / "out", rep["exposure"]
        self.assertEqual((ex["mode"], ex["locked_on_frame"], ex["deferred_frames"]), ("auto", 1, [0]))
        locked = ex["value"]
        key = lambda name: float(T.exposure_from_reference(torch.from_numpy(read_exr(out / name)).permute(2, 0, 1)[None]))   # noqa: E731
        self.assertAlmostEqual(locked, key("denoised_0001.exr"), delta=0.01 * locked)    # keyed on the first LIT frame's own denoised output
        self.assertGreater(key("denoised_0000.exr"), 20 * locked)                # premise: keying on the black frame would be ~45x too bright
        self.assertLess(locked, 1.0)
        for i in range(4):
            png = load_png(out / f"denoised_{i:04d}.png")
            if i:
                self.assertTrue(90 < png.mean() < 200 and (png >= 250).all(axis=2).mean() < 0.1, (i, png.mean()))    # not blown out
            self.assertLessEqual(max_diff(png, display_u8(read_exr(out / f"denoised_{i:04d}.exr"), locked)), 1, f"PNG {i} at THE exposure")
            left, right = panel_halves(out / f"compare_{i:04d}.png")
            self.assertTrue(np.array_equal(right, png), f"panel {i}: its LuminaRT half is the PNG")
            self.assertLessEqual(max_diff(left, display_u8(load_exr(seq / f"frame_{i:04d}_seedA.exr")["noisy"], locked)), 1, f"panel {i}: input half, same exposure")
        self.assertLess(load_png(out / "denoised_0000.png").mean(), 20)          # the black frame stays dark
        from PIL import Image
        with Image.open(out / "compare.gif") as gif:
            self.assertEqual(gif.n_frames, 4)                                    # the late frame is in its place, not appended
        self.assertEqual([p.name for p in out.iterdir() if p.name.startswith(".") or ".partial" in p.name], [])
        with mock.patch.object(S.shutil, "which", return_value=None):            # --no-save-exr: the black start goes through a temporary spill file
            rep2 = self.run_seq(seq, self.tmp / "out2", "--no-save-exr", "--save-compare")
        out2 = self.tmp / "out2"
        self.assertEqual((rep2["exposure"]["locked_on_frame"], rep2["exposure"]["deferred_frames"]), (1, [0]))
        self.assertEqual(list(out2.glob("*.exr")), [])
        self.assertEqual([p.name for p in out2.iterdir() if p.name.startswith(".")], [], "the spill folder is deleted")
        for i in range(4):
            self.assertLessEqual(max_diff(load_png(out2 / f"denoised_{i:04d}.png"), load_png(out / f"denoised_{i:04d}.png")), 2, i)
        manual = self.run_seq(seq, self.tmp / "out3", "--exposure", "2.0")       # a number is a number: nothing waits, nothing is deferred
        self.assertEqual((manual["exposure"]["value"], manual["exposure"]["locked_on_frame"], manual["exposure"]["deferred_frames"]), (2.0, None, []))

    # ---- the web UI's 'before' frames ----
    def test_the_noisy_png_is_the_exposure_exact_1_spp_input_and_only_written_on_request(self):
        """--save-noisy-png: noisy_XXXX.png = the 1-SPP input at the very exposure of denoised_XXXX.png, identical to the input half of compare_XXXX.png
        (compare_panels is the exact inverse of side_by_side); a default run writes none and its report keeps its keys; the black start of a shot waits for
        the locked exposure like its other PNGs; on its own the flag writes only the input PNGs."""
        from PIL import Image
        frames, rotations = real_frames([0, 1, 2])
        frames[0]["noisy"][:] = 0.0                                              # a black first frame: its noisy PNG is deferred like its denoised one
        seq = write_sequence(self.tmp / "in", frames, meta={"camera_world_to_view": rotations})
        with mock.patch.object(S.shutil, "which", return_value=None):
            rep = self.run_seq(seq, self.tmp / "out", "--save-compare", "--save-noisy-png")
        out, locked = self.tmp / "out", rep["exposure"]["value"]
        self.assertEqual(rep["outputs"]["files_written"], {"exr": 3, "png": 3, "compare": 3, "noisy_png": 3})
        for i in range(3):
            noisy = load_png(out / f"noisy_{i:04d}.png")
            left, right = panel_halves(out / f"compare_{i:04d}.png")
            self.assertTrue(np.array_equal(noisy, left), f"noisy_{i:04d}.png is the input half of its compare panel")
            self.assertLessEqual(max_diff(noisy, display_u8(load_exr(seq / f"frame_{i:04d}_seedA.exr")["noisy"], locked)), 1, f"frame {i}: the input at THE exposure")
            with Image.open(out / f"compare_{i:04d}.png") as panel:
                a, b = S.compare_panels(panel, 512, 512)
            self.assertTrue(np.array_equal(a, noisy) and np.array_equal(b, load_png(out / f"denoised_{i:04d}.png")), f"compare_panels of frame {i}")
        self.assertEqual(int(load_png(out / "noisy_0000.png").max()), 0)         # the black frame stays black
        with self.assertRaises(S.InputError):
            S.compare_panels(Image.new("RGB", (64, 40)), 512, 512)
        plain = self.run_seq(seq, self.tmp / "plain")                            # the defaults: no noisy PNGs, the report keeps its keys
        self.assertEqual(list((self.tmp / "plain").glob("noisy_*")), [])
        self.assertEqual(plain["outputs"]["files_written"], {"exr": 3, "png": 3, "compare": 0})
        only = self.run_seq(seq, self.tmp / "only", "--no-save-exr", "--no-save-png", "--save-noisy-png")
        self.assertEqual(sorted(p.name for p in (self.tmp / "only").glob("*.png")), ["noisy_0000.png", "noisy_0001.png", "noisy_0002.png"])
        self.assertEqual(only["outputs"]["files_written"], {"exr": 0, "png": 0, "compare": 0, "noisy_png": 3})
        self.assertEqual([p.name for p in (self.tmp / "only").iterdir() if p.name.startswith(".")], [], "no spill folder is left behind")

    def test_when_every_frame_is_black_the_auto_exposure_falls_back_to_one(self):
        frames, rotations = real_frames([0, 1])
        for f in frames:
            f["noisy"][:] = 0.0
        seq = write_sequence(self.tmp / "in", frames, meta={"camera_world_to_view": rotations})
        rep = self.run_seq(seq, self.tmp / "out")
        ex = rep["exposure"]
        self.assertEqual((ex["value"], ex["mode"], ex["locked_on_frame"], ex["deferred_frames"]), (1.0, "auto", None, [0, 1]))
        self.assertTrue(any("every frame is black" in n for n in rep["notes"]), rep["notes"])
        for i in range(2):                                                       # every PNG is written, at exposure 1.0
            exr = read_exr(self.tmp / "out" / f"denoised_{i:04d}.exr")
            self.assertLessEqual(max_diff(load_png(self.tmp / "out" / f"denoised_{i:04d}.png"), display_u8(exr, 1.0)), 1)

    def test_a_single_firefly_cannot_make_a_black_frame_look_lit_or_skew_the_exposure(self):
        frames, rotations = real_frames([0, 1])
        frames[0]["noisy"][:] = 0.0
        frames[0]["noisy"][100, 100] = 1e6                                       # black but for one hot pixel
        rep = self.run_seq(write_sequence(self.tmp / "a", frames, meta={"camera_world_to_view": rotations}), self.tmp / "oa")
        self.assertEqual((rep["exposure"]["locked_on_frame"], rep["exposure"]["deferred_frames"]), (1, [0]))
        plain, rot = real_frames([1])
        fire, _ = real_frames([1])
        fire[0]["noisy"][100, 100] = 1e6                                         # the same lit frame with a 1e6 firefly
        e_plain = self.run_seq(write_sequence(self.tmp / "b", plain, meta={"camera_world_to_view": rot}), self.tmp / "ob")["exposure"]["value"]
        e_fire = self.run_seq(write_sequence(self.tmp / "c", fire, meta={"camera_world_to_view": rot}), self.tmp / "oc")["exposure"]["value"]
        self.assertAlmostEqual(e_fire / e_plain, 1.0, delta=0.01)

    # ---- M4: gaps in the frame numbers ----
    def test_gaps_in_the_frame_numbers_reset_the_history_at_every_gap(self):
        seq = copy_real(self.tmp / "gaps", range(4), labels=[1, 3, 5, 7])
        rep = self.run_seq(seq, self.tmp / "out")
        self.assertEqual(rep["history_resets"], [{"frame": n, "reason": "gap"} for n in (3, 5, 7)])
        self.assertEqual((rep["frames_using_history"], rep["frame_number_gaps"]), ([], [3, 5, 7]))
        self.assertTrue(any("not consecutive" in n for n in rep["notes"]), rep["notes"])
        self.run_seq(seq, self.tmp / "spatial", "--spatial-only")
        for n in (1, 3, 5, 7):                                                   # every frame starts over: what an engine without any history gives
            np.testing.assert_allclose(read_exr(self.tmp / "out" / f"denoised_{n:04d}.exr"), read_exr(self.tmp / "spatial" / f"denoised_{n:04d}.exr"),
                                       rtol=1e-3, atol=1e-3, err_msg=f"frame {n}")
        mixed = self.run_seq(copy_real(self.tmp / "mixed", range(5), labels=[1, 2, 4, 5, 6]), self.tmp / "out2")     # one gap among neighbours
        self.assertEqual((mixed["history_resets"], mixed["frames_using_history"]), ([{"frame": 4, "reason": "gap"}], [2, 5, 6]))
        control = self.run_seq(copy_real(self.tmp / "control", range(4), labels=[1, 2, 3, 4]), self.tmp / "out3")    # the same frames, consecutive
        self.assertEqual((control["history_resets"], control["frames_using_history"], control["frame_number_gaps"]), ([], [2, 3, 4], []))
        self.assertGreater(float(np.abs(read_exr(self.tmp / "out3" / "denoised_0004.exr") - read_exr(self.tmp / "spatial" / "denoised_0007.exr")).max()), 1e-2)

    def test_a_cut_or_a_camera_change_at_a_gap_is_reported_with_its_own_reason(self):
        seq = copy_real(self.tmp / "in", range(4), labels=[1, 3, 5, 6])
        meta = json.loads((seq / "meta.json").read_text())
        meta["auto_cut_frames"] = [5]                                            # what the bridge writes when the active camera switches at frame 5
        (seq / "meta.json").write_text(json.dumps(meta))
        rep = self.run_seq(seq, self.tmp / "out", "--cut-frames", "3,5")
        self.assertEqual(rep["history_resets"], [{"frame": 3, "reason": "cut"}, {"frame": 5, "reason": "camera_change"}])
        self.assertEqual(rep["frames_using_history"], [6])
        rep = self.run_seq(seq, self.tmp / "out2")                               # without cuts the same two frames are gaps
        self.assertEqual(rep["history_resets"], [{"frame": 3, "reason": "gap"}, {"frame": 5, "reason": "gap"}])
        messages = []
        S.run(args_for(seq, self.tmp / "out3", "--cut-frames", "3"), engine=self.engine, log=messages.append)
        self.assertTrue(any("history reset at frame 3: cut" in m for m in messages), messages)      # the reason is printed, not only recorded
        self.assertTrue(any("history reset at frame 5: gap" in m for m in messages), messages)

    # ---- M5: the working space ----
    def test_the_working_space_of_meta_json_is_recorded_and_a_foreign_one_is_warned(self):
        seq = copy_real(self.tmp / "in", [0])
        for i, value in enumerate(("ACEScg", "Linear Rec.709", None)):
            meta = json.loads((seq / "meta.json").read_text())
            meta.pop("working_space", None)
            if value:
                meta["working_space"] = value
            (seq / "meta.json").write_text(json.dumps(meta))
            messages = []
            rep = S.run(args_for(seq, self.tmp / f"out{i}"), engine=self.engine, log=messages.append)
            self.assertEqual(rep["working_space"], value)
            self.assertEqual(json.loads((self.tmp / f"out{i}" / "report.json").read_text())["working_space"], value)
            warned = [m for m in messages if m.startswith("warning:") and "working space" in m]
            if value == "ACEScg":
                self.assertEqual(len(warned), 1, messages)                       # printed once, as it happens ...
                self.assertIn("'ACEScg'", warned[0])
                self.assertTrue(any("working space" in n and "ACEScg" in n for n in rep["notes"]), rep["notes"])   # ... and recorded
                self.assertFalse([m for m in messages if m.startswith("note:") and "working space" in m], "not repeated at the end")
            else:
                self.assertEqual(warned, [])
                self.assertFalse([n for n in rep["notes"] if "working space" in n])

    # ---- L6: the compare animation inside a real run ----
    def test_a_failing_ffmpeg_in_a_run_falls_back_to_the_gif_and_stale_frames_stay_out_of_the_list(self):
        from PIL import Image
        seq = copy_real(self.tmp / "in", range(3))
        out = self.tmp / "out"
        out.mkdir()
        Image.new("RGB", (64, 32), (200, 0, 0)).save(out / "compare_0099.png")   # a stale frame of an earlier run, in the output folder
        real_run, seen = subprocess.run, {}

        def fake_run(cmd, **kwargs):
            if cmd and cmd[0] == "ffmpeg-stub":                                  # only the stand-in ffmpeg: the rest of the process runs as usual
                seen["list"] = Path(cmd[cmd.index("-i") + 1]).read_text(encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 1, "", "Unknown encoder 'libx264'")
            return real_run(cmd, **kwargs)
        with mock.patch.object(S.shutil, "which", return_value="ffmpeg-stub"), mock.patch.object(S.subprocess, "run", fake_run):
            messages = []
            rep = S.run(args_for(seq, out, "--save-compare"), engine=self.engine, log=messages.append)
        self.assertEqual([line for line in seen["list"].splitlines() if line.startswith("file ")],
                         ["file 'compare_0000.png'", "file 'compare_0001.png'", "file 'compare_0002.png'", "file 'compare_0002.png'"])
        self.assertNotIn("compare_0099", seen["list"])
        self.assertEqual(rep["outputs"]["compare_animation"], "compare.gif")
        with Image.open(out / "compare.gif") as gif:
            self.assertEqual(gif.n_frames, 3)
        self.assertTrue(any(m.startswith("warning: ffmpeg failed") for m in messages), messages)
        self.assertTrue(any(m.startswith("note: ffmpeg failed") and "compare.gif written instead" in m for m in messages), messages)   # still summed up at the end
        self.assertTrue(any("ffmpeg failed" in n and "compare.gif written instead" in n for n in rep["notes"]), rep["notes"])
        self.assertEqual(sorted(p.name for p in out.glob("compare*") if not p.name.startswith("compare_0")), ["compare.gif"])
        self.assertTrue((out / "compare_0099.png").is_file())


# --------------------------------------------------------------------------- #
# the stability guard in the real engine (v3.0.1)
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_GPU, NEED_GPU)
class TestStabilityGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = D.DenoiserEngine()
        cls.engine.vram.attempts = 1
        cls.seq = D.Sequence(SEQ19, with_ref=False).load_all()

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        torch.cuda.empty_cache()

    def setUp(self):
        self.engine.stability_guard = True
        self.engine.set_temporal(True)
        self.engine.reset_history()

    def tearDown(self):
        self.engine.stability_guard = True
        self.engine.set_temporal(True)
        self.engine.reset_history()

    def run_static(self, kind, level, frames, guard=True, p=0.3, keep=()):
        """The engine on `frames` consecutive static frames -> (the largest linear value of every frame, {index: linear on the CPU for the indexes in keep},
        the GuardStats of every frame)."""
        self.engine.stability_guard = guard
        self.engine.reset_history()
        peaks, kept, stats = [], {}, []
        for k in range(frames):
            res = self.engine.denoise(static_frame(kind, level, k, p))
            peaks.append(float(torch.nan_to_num(res.linear, nan=0.0, posinf=3e38).max()))
            stats.append(res.guard)
            if k in keep:
                kept[k] = res.linear.cpu()
        return peaks, kept, stats

    def poisoned(self, at, poison):
        """mock.patch for engine._run: after the real ORT run number `at` (counted from here) `poison(y)` edits the engine's fp16 output buffer in place."""
        real, calls = self.engine._run, {"n": 0}

        def run():
            real()
            if calls["n"] == at:
                poison(self.engine._y)
            calls["n"] += 1
        return mock.patch.object(self.engine, "_run", run)

    def test_a_static_hdr_glint_stays_bounded_for_240_frames_without_any_runaway_or_placeholder(self):
        level = 2700.0                                                           # the chrome highlight of the unseen 240-frame test shot
        peaks, kept, stats = self.run_static("glint", level, 240, keep=(239,))
        self.assertTrue(all(math.isfinite(x) for x in peaks))
        self.assertLess(max(peaks[1:]), 1e4, "no runaway")                       # (frame 0 has no history: it is the spatial network's own output, untouched)
        self.assertLessEqual(max(peaks[1:]), level * 1.01, "nothing is brighter than the brightest sample around it")
        self.assertLess(float(kept[239].max()), 1e29, "never a 1e30 placeholder")
        self.assertEqual((sum(g.nonfinite_pixels for g in stats), [g.history_dropped for g in stats if g.history_dropped]), (0, []))
        self.assertGreater(sum(g.limited_pixels for g in stats), 0, "the guard must really have limited something on this shot")
        self.assertLess(max(g.runaway_pixels for g in stats), D.RUNAWAY_FRAME_FRACTION * 512 * 512, "pixels at the patch's edge may run away; the frame as a whole does not")
        region = float(kept[239][:, 192:256, 192:256].mean())
        self.assertTrue(0.3 * 810 < region < 3.0 * 810, region)                  # the patch's true mean is 0.3 * 2700 = 810: bounded, not exact
        peaks_off, _, _ = self.run_static("glint", level, 40, guard=False)
        self.assertGreater(max(peaks_off), 1e4, "the premise: the unguarded v3.0.0 loop runs away on this very shot within a few frames")

    def test_a_noise_free_emitter_keeps_its_radiance_whatever_it_is(self):
        for level in (100.0, 1000.0, 1e5):
            with self.subTest(level=level):
                peaks, kept, _ = self.run_static("emitter", level, 100, keep=(99,))
                inner = float(kept[99][:, 200:248, 200:248].mean())              # well inside the 64 x 64 square
                self.assertTrue(0.9 * level < inner < 1.05 * level, inner)
                self.assertLessEqual(max(peaks[1:]), 1.05 * level)
        peaks_off, _, _ = self.run_static("emitter", 1000.0, 30, guard=False)
        self.assertGreater(max(peaks_off), 1e5, "the premise: the unguarded loop runs away at the emitter's edge (100 x its radiance) within 30 frames")

    def test_a_frame_without_history_is_untouched_and_one_with_history_changes_only_what_it_reports_as_limited(self):
        limited = []
        for t in range(self.seq.n - 1):                                          # frame t on its own (no history), then frame t + 1 on top of it
            first, second = {}, {}
            for guard in (False, True):
                self.engine.stability_guard = guard
                self.engine.reset_history()
                r0 = self.engine.denoise(self.seq.frame(t))
                first[guard] = (r0.linear.clone(), r0.guard)
                r1 = self.engine.denoise(self.seq.frame(t + 1))
                second[guard] = (r1.linear.clone(), r1.guard)
            self.assertTrue(torch.equal(first[False][0], first[True][0]), f"frame {t} has no history: bit-identical to v3.0.0")
            self.assertEqual((first[True][1].limited_pixels, first[True][1].runaway_pixels), (0, 0))
            plain, guarded, g = second[False][0], second[True][0], second[True][1]
            self.assertEqual(int((plain != guarded).any(0).sum()), g.limited_pixels, t)       # where the guard acts is where it says
            self.assertEqual((g.nonfinite_pixels, g.runaway_pixels, g.history_dropped), (0, 0, None))
            limited.append(g.limited_pixels)
        self.assertGreater(sum(limited), 0, "premise: some frame of seq_0019 has pixels above their ceiling")
        self.assertLess(max(limited), 1000, "a handful of highlight pixels, not the image")

    def test_a_non_finite_network_output_is_replaced_by_the_noisy_value_and_drops_the_history(self):
        def poison(y):
            y[0, :, 10:20, 10:20] = float("nan")
            y[0, 1, 30, 30] = float("inf")
            y[0, 2, 40, 40] = -float("inf")
        frames = [self.seq.frame(t) for t in range(5)]
        with self.poisoned(1, poison):
            results = [self.engine.denoise(f) for f in frames]
        bad = results[1]
        self.assertEqual((bad.guard.nonfinite_pixels, bad.guard.nonfinite_values, bad.guard.history_dropped), (102, 302, "nonfinite_reset"))
        for r in results:
            self.assertTrue(bool(torch.isfinite(r.linear).all()) and bool(torch.isfinite(r.log).all()), r.frame_index)
            self.assertLess(float(r.linear.max()), 1e29, "no 1e30 placeholder")
        f = frames[1].to(self.engine.device, inputs_only=True)                   # the fallback is the frame's own noisy value, held to the ceiling
        noisy_log, flag = D.log_demod(f.noisy[None], f.albedo[None], self.engine.eps)
        den = torch.where(flag > 0.5, 1.0, f.albedo[None]) + self.engine.eps
        want = torch.minimum(noisy_log, D.stability_ceiling(noisy_log, den))[0]
        for y, x in ((10, 10), (15, 12), (19, 19)):
            torch.testing.assert_close(bad.log[:, y, x], want[:, y, x], atol=1e-6, rtol=0)
        torch.testing.assert_close(bad.log[1, 30, 30], want[1, 30, 30], atol=1e-6, rtol=0)
        torch.testing.assert_close(bad.log[2, 40, 40], want[2, 40, 40], atol=1e-6, rtol=0)
        self.assertEqual((results[2].history_used, results[2].history_reset), (False, "nonfinite_reset"))   # the next frame starts over ...
        self.assertEqual((results[3].history_used, results[3].history_reset), (True, None))                  # ... and the one after it uses that
        self.assertEqual([r.guard.nonfinite_pixels for r in results], [0, 102, 0, 0, 0])

    def test_the_spatial_only_mode_has_no_ceiling_but_still_never_outputs_a_non_finite_value(self):
        frame = self.seq.frame(2)
        self.engine.set_temporal(False)
        self.engine.stability_guard = False
        plain = self.engine.denoise(frame).linear.clone()
        self.engine.stability_guard = True
        guarded = self.engine.denoise(frame)
        self.assertTrue(torch.equal(plain, guarded.linear), "no recurrence, no ceiling: bit-identical to v3.0.0")
        self.assertEqual((guarded.guard.limited_pixels, guarded.guard.nonfinite_pixels), (0, 0))
        with self.poisoned(0, lambda y: y.__setitem__((0, slice(None), slice(5, 9), slice(5, 9)), float("inf"))):
            bad = self.engine.denoise(frame)
        self.assertEqual(bad.guard.nonfinite_pixels, 16)
        self.assertTrue(bool(torch.isfinite(bad.linear).all()) and float(bad.linear.max()) < 1e29)
        self.assertEqual(self.engine.denoise(frame).history_reset, "spatial-only")

    def test_a_frame_whose_output_runs_away_over_a_region_drops_the_history(self):
        def poison(y):
            y[0, :, 100:228, 100:228] += 8.0                                     # 128 x 128 = 16384 pixels (6 % of the frame), e^8 x above what the input supports
        frames = [self.seq.frame(t) for t in range(4)]
        with self.poisoned(1, poison):
            results = [self.engine.denoise(f) for f in frames]
        bad = results[1].guard
        self.assertGreater(bad.runaway_pixels, 0.05 * 512 * 512)
        self.assertEqual(bad.history_dropped, "runaway_reset")
        self.assertEqual((results[2].history_used, results[2].history_reset), (False, "runaway_reset"))
        self.assertEqual((results[3].history_used, results[3].history_reset), (True, None))
        self.assertLess(float(results[1].linear[:, 100:228, 100:228].max()), 1e4, "limited to its ceiling regardless")
        self.assertEqual(sum(r.guard.history_dropped is not None for r in results), 1, "only the poisoned frame drops the history")


# --------------------------------------------------------------------------- #
# the bridge with a stand-in Blender (no Blender, and no GPU for the plumbing tests)
# --------------------------------------------------------------------------- #
FAKE_BLENDER = textwrap.dedent('''
    import json, os, shutil, sys, time
    mode, argv = os.environ["FAKE_MODE"], sys.argv[1:]
    get = lambda flag, default=None: argv[argv.index(flag) + 1] if flag in argv else default
    out, blend = get("--out"), get("--blend")
    open(os.environ["FAKE_LOG"], "a").write(json.dumps({"argv": argv, "out": out}) + "\\n")
    if mode == "error":
        print("[export] opening", blend); print("LUMINART_ERROR: the scene 'Scene' has no active camera at frame 1", file=sys.stderr); sys.exit(2)
    if mode == "crash":
        raise RuntimeError("boom in the export")
    if mode == "hang":
        open(os.environ["FAKE_PIDFILE"], "w").write(str(os.getpid())); time.sleep(300)
    if mode == "hang-after-frames":  # a render in progress: frames written (one still partial), no meta.json yet
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "frame_0000_seedA.exr"), "wb").write(b"x"); open(os.path.join(out, "frame_0001_partial.exr"), "wb").write(b"x")
        open(os.environ["FAKE_PIDFILE"], "w").write(str(os.getpid())); time.sleep(300)
    if mode == "silent":
        sys.exit(0)
    first, _, last = get("--frames", "1:3").partition(":")
    first, last = int(first), int(last or first)
    n = last - first + 1
    os.makedirs(out, exist_ok=True)
    src = os.environ.get("FAKE_SRC")
    for i in range(n):
        dst = os.path.join(out, f"frame_{i:04d}_seedA.exr")
        if src: shutil.copyfile(os.path.join(src, f"frame_{i % 8:04d}_seedA.exr"), dst)
        else: open(dst, "wb").write(b"x")
    rot = json.load(open(os.path.join(src, "meta.json")))["camera_world_to_view"] if src else [[[1,0,0],[0,1,0],[0,0,1]]] * 8
    meta = {"source": "fake", "seq_len": n, "frames_rendered": n, "resolution": 512, "width": 512, "height": 512, "blender_frames": list(range(first, last + 1)),
            "gpu_backend": "OPTIX", "reference_frames": [], "camera_world_to_view": [rot[i % 8] for i in range(n)], "blender_version": "5.3.1",
            "blend_file": os.path.basename(blend), "auto_cut_frames": json.loads(os.environ.get("FAKE_AUTOCUTS", "[]")),
            "export": {"warnings": ["a warning from the export"], "original": {"scene": "Scene"}}}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    if mode == "modify-blend":
        open(blend, "ab").write(b"x")
    print(f"[export] done: {n} frame(s)")
''')


class BridgeCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.blend = self.tmp / "scene.blend"
        self.blend.write_bytes(b"BLENDER-v503" + os.urandom(200))
        self.fake = self.tmp / "fake_blender.py"
        self.fake.write_text(FAKE_BLENDER)
        self.log = self.tmp / "fake.log"
        self.env = {"FAKE_LOG": str(self.log), "FAKE_PIDFILE": str(self.tmp / "pid"), "FAKE_MODE": "ok"}
        self.messages = []
        real_mkdtemp = tempfile.mkdtemp  # the bridge's temporary pass folders live (and die) inside this test's own folder
        patcher = mock.patch.object(R.tempfile, "mkdtemp", lambda **kw: real_mkdtemp(dir=str(self.tmp), **kw))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def args(self, *extra, out=None):
        return R.parse_args(["--blend", str(self.blend), "--output", str(out or self.tmp / "out"), "--blender", sys.executable, *map(str, extra)])

    def fake_command(self, blender, script, *script_args, flags=()):
        self.flags = flags
        return [sys.executable, str(self.fake), *map(str, script_args)]

    def stub_denoise(self, args, out, work, cuts, log):
        self.denoised_cuts = cuts
        (out / "report.json").write_text(json.dumps({"stub": True}))
        return 0.1, ["stub"]

    @contextlib.contextmanager
    def patched(self, mode="ok", denoise=True, **env):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.dict(os.environ, {**self.env, "FAKE_MODE": mode, **env}))
        stack.enter_context(mock.patch.object(R, "blender_command", self.fake_command))
        if denoise:
            stack.enter_context(mock.patch.object(R, "denoise_passes", self.stub_denoise))
        with stack:
            yield

    def run_bridge(self, *extra, mode="ok", denoise=True, out=None, **env):
        with self.patched(mode, denoise, **env):
            return R.run(self.args(*extra, out=out), log=self.messages.append)

    # ---- helpers shared by the bridge tests ----
    def interrupt_when(self, marker):
        """A thread that fires Ctrl-C (a KeyboardInterrupt in the main thread) once the file `marker` exists, i.e. once the stand-in child runs."""
        def fire():
            deadline = time.monotonic() + 60
            while not Path(marker).exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.3)
            _thread.interrupt_main()
        thread = threading.Thread(target=fire, daemon=True)
        thread.start()
        return thread

    def assertProcessGone(self, pid):
        pid = str(pid).strip()
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout if os.name == "nt" else \
            subprocess.run(["ps", "-p", pid], capture_output=True, text=True).stdout
        self.assertNotIn(pid, listing, "the child process must be gone")

    def sleeper(self, name="sleeper.py"):
        """A script that records its pid in the file given as argument and then sleeps for five minutes."""
        path = self.tmp / name
        path.write_text("import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(300)\n")
        return path


class TestBridgeHelpers(BridgeCase):
    """The parts of the bridge that need neither the exported graphs nor a stand-in run of the whole thing."""

    def test_argument_validation(self):
        base = ["--blend", str(self.blend), "--output", str(self.tmp / "o")]
        defaults = R.parse_args(base)
        self.assertEqual((defaults.res, defaults.spp, defaults.seed, defaults.frames, defaults.ref_spp, defaults.timeout), ("512", 1, 0, None, None, 3600.0))
        self.assertEqual((defaults.keep_passes, defaults.work_dir, defaults.cut_frames, defaults.blender), (False, None, [], None))
        ok = R.parse_args([*base, "--res", "720p", "--frames", "5:9", "--spp", "4", "--seed", "7", "--cut-frames", "6, 8", "--ref-spp", "64",
                           "--ref-frames", "5,9", "--timeout", "90", "--keep-passes", "--work-dir", "w"])
        self.assertEqual((ok.res, ok.frames, ok.spp, ok.seed, ok.cut_frames, ok.ref_spp, ok.ref_frames, ok.timeout), ("720p", (5, 9), 4, 7, [6, 8], 64, [5, 9], 90.0))
        self.assertEqual(R.parse_args([*base, "--frames", "1:1"]).frames, (1, 1))
        self.assertEqual(R.parse_args([*base, "--frames", "12"]).frames, (12, 12))
        self.assertEqual(R.parse_args([*base, "--ref-frames", "all"]).ref_frames, "all")
        for bad in (["--res", "4k"], ["--res", "1080"], ["--frames", "5:2"], ["--frames", "a:b"], ["--spp", "0"], ["--spp", "x"], ["--timeout", "-1"],
                    ["--timeout", "0"], ["--cut-frames", "a"], ["--ref-spp", "0"]):
            with self.subTest(bad), self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                R.parse_args([*base, *bad])
            self.assertEqual(cm.exception.code, 2)

    def test_the_sky_history_and_noisy_png_options_reach_the_denoiser_only_when_set(self):
        base = ["--blend", str(self.blend), "--output", str(self.tmp / "o")]
        defaults = R.parse_args(base)
        self.assertEqual((defaults.sky_history, defaults.save_noisy_png), ("reset", False))
        seen = []

        def fake_run_logged(cmd, **kwargs):
            seen.append(cmd)
            return 0, []
        with mock.patch.object(R, "run_logged", fake_run_logged):
            R.denoise_passes(defaults, self.tmp / "o", self.tmp / "w", [], quiet)
            R.denoise_passes(R.parse_args([*base, "--sky-history", "keep", "--save-noisy-png", "--save-compare"]), self.tmp / "o", self.tmp / "w", [], quiet)
        plain, flagged = seen
        self.assertNotIn("--sky-history", plain)                                 # the default command line of v3.0.x is unchanged
        self.assertNotIn("--save-noisy-png", plain)
        self.assertEqual(flagged[flagged.index("--sky-history") + 1], "keep")
        self.assertIn("--save-noisy-png", flagged)
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            R.parse_args([*base, "--sky-history", "maybe"])
        self.assertEqual(cm.exception.code, 2)

    def test_run_logged_merges_stderr_keeps_a_tail_and_reports_the_return_code(self):
        code, tail = R.run_logged([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"],
                                  timeout=60, log_path=self.tmp / "l.log")
        self.assertEqual(code, 3)
        self.assertEqual(sorted(tail), ["err", "out"])
        self.assertEqual(sorted((self.tmp / "l.log").read_text().split()), ["err", "out"])
        echoed = []
        with contextlib.redirect_stdout(io.StringIO()):
            R.run_logged([sys.executable, "-c", "print('keep'); print('skip')"], timeout=60, log_path=self.tmp / "l2.log", echo=lambda l: echoed.append(l) or l.startswith("keep"))
        self.assertEqual([e.strip() for e in echoed], ["keep", "skip"])
        with self.assertRaisesRegex(R.BridgeError, "could not start"):
            R.run_logged([str(self.tmp / "nothing.exe")], timeout=5, log_path=self.tmp / "l3.log")

    def test_remove_passes_deletes_only_its_own_files(self):
        work = self.tmp / "w"
        work.mkdir()
        for name in ("frame_0000_seedA.exr", "frame_0000_ref.exr", "frame_0001_partial.exr", "meta.json", "notes.txt", "frame_0000_seedB.exr"):
            (work / name).write_bytes(b"x")
        R.remove_passes(work, created=True)
        self.assertEqual(sorted(p.name for p in work.iterdir()), ["frame_0000_seedB.exr", "notes.txt"])   # the folder is not empty: kept
        R.remove_passes(work, created=False)
        self.assertTrue(work.exists())

    def test_blender_is_found_from_the_option_the_environment_the_path_or_the_install_folder(self):
        import generate_dataset as G
        self.assertEqual(G.find_blender("x.exe"), "x.exe")
        with mock.patch.dict(os.environ, {"LUMINART_BLENDER": "from_env.exe"}):
            self.assertEqual(G.find_blender(None), "from_env.exe")
            self.assertEqual(G.find_blender("explicit.exe"), "explicit.exe")

    def test_ctrl_c_stops_the_child_process_before_it_propagates(self):
        pid_file = self.tmp / "child.pid"
        interrupter = self.interrupt_when(pid_file)
        t0 = time.perf_counter()
        with self.assertRaises(KeyboardInterrupt):
            R.run_logged([sys.executable, str(self.sleeper()), str(pid_file)], timeout=120, log_path=self.tmp / "l.log")
        interrupter.join(10)
        self.assertLess(time.perf_counter() - t0, 30.0, "Ctrl-C must reach the polling loop within a fraction of a second, not after the child")
        self.assertProcessGone(pid_file.read_text())
        pid_file.unlink()
        code, _ = R.run_logged([sys.executable, "-c", "pass"], timeout=60, log_path=self.tmp / "l2.log")          # the poll loop still returns normally
        self.assertEqual(code, 0)
        code, tail = R.run_logged([sys.executable, str(self.sleeper()), str(pid_file)], timeout=1.5, log_path=self.tmp / "l3.log")
        self.assertIsNone(code, "the timeout still kills the tree and reports None")
        self.assertProcessGone(pid_file.read_text())


@unittest.skipUnless(ONNX["512"].exists(), NEED_512)
class TestBridgeUnits(BridgeCase):
    """The whole bridge against a stand-in Blender and a stub denoiser: prepare() needs the exported 512 graph to exist."""

    def test_a_missing_or_foreign_blend_file_and_missing_pieces_are_rejected_before_blender_starts(self):
        with self.patched():
            with self.assertRaisesRegex(R.BridgeError, "does not exist"):
                R.run(R.parse_args(["--blend", str(self.tmp / "none.blend"), "--output", str(self.tmp / "o")]), log=quiet)
            (self.tmp / "text.blend").write_text("print('hello')")
            with self.assertRaisesRegex(R.BridgeError, "not a Blender file"):
                R.run(R.parse_args(["--blend", str(self.tmp / "text.blend"), "--output", str(self.tmp / "o")]), log=quiet)
            with self.assertRaisesRegex(R.BridgeError, "Blender executable not found"):
                R.run(R.parse_args(["--blend", str(self.blend), "--output", str(self.tmp / "o"), "--blender", str(self.tmp / "no_blender.exe")]), log=quiet)
            with self.assertRaisesRegex(R.BridgeError, "outside --frames 1:4"):
                R.run(self.args("--frames", "1:4", "--cut-frames", "9"), log=quiet)
        self.assertFalse(self.log.exists(), "Blender must not have been started")
        self.assertFalse((self.tmp / "o").exists())
        for z in (b"\x1f\x8b" + b"\0" * 8, b"\x28\xb5\x2f\xfd" + b"\0" * 8, b"BLENDER-v300"):    # gzip, zstd and plain headers are Blender files
            (self.tmp / "z.blend").write_bytes(z)
            self.assertTrue(R.looks_like_blend(self.tmp / "z.blend"))

    def test_protected_output_and_work_folders_are_refused(self):
        for name in ("dataset", "checkpoints", "runs"):
            with self.patched(), self.assertRaisesRegex(R.BridgeError, "refusing to write"):
                R.run(self.args(out=ROOT / name / "x"), log=quiet)
            with self.patched(), self.assertRaisesRegex(R.BridgeError, "refusing to write --work-dir"):
                R.run(self.args("--work-dir", ROOT / name / "w"), log=quiet)
        self.assertFalse(self.log.exists())

    def test_a_non_empty_work_dir_is_refused_and_nothing_in_it_is_ever_deleted(self):
        work = self.tmp / "mywork"
        work.mkdir()
        precious = work / "precious.txt"
        precious.write_text("keep me")
        with self.patched(), self.assertRaisesRegex(R.BridgeError, "not empty.*denoise_seq.py --input"):
            R.run(self.args("--work-dir", work), log=quiet)
        self.assertEqual(precious.read_text(), "keep me")
        self.assertFalse(self.log.exists())
        precious.unlink()                                                        # an empty folder of the user's: used, cleaned, but kept
        self.run_bridge("--work-dir", work, "--frames", "1:2")
        self.assertTrue(work.is_dir() and not any(work.iterdir()), "the user's own (empty) folder is emptied of our files, not removed")

    def test_1080p_warns_about_vram_and_the_other_presets_do_not(self):
        if not ONNX["1080p"].exists():
            self.skipTest("luminart_1080p_fp16.onnx not exported")
        self.run_bridge("--res", "1080p", "--frames", "1:2")
        warnings = [m for m in self.messages if "VRAM warning" in m]
        self.assertEqual(len(warnings), 1)
        self.assertIn("4.4 GB", warnings[0])
        self.assertIn("6 GB", warnings[0])
        self.messages.clear()
        self.run_bridge("--res", "512", "--frames", "1:2")
        self.assertFalse([m for m in self.messages if "VRAM" in m])
        worker = json.loads(self.log.read_text().splitlines()[0])["argv"]
        self.assertEqual((worker[worker.index("--width") + 1], worker[worker.index("--height") + 1]), ("1920", "1080"))

    def test_blender_flags_and_the_blend_are_passed_safely(self):
        self.run_bridge("--frames", "101:103", "--spp", "2", "--seed", "5", "--cut-frames", "102", "--ref-spp", "16", "--ref-frames", "101,103")
        self.assertEqual(self.flags, ("--disable-autoexec",))
        argv = json.loads(self.log.read_text().splitlines()[0])["argv"]
        get = lambda flag: argv[argv.index(flag) + 1]
        self.assertEqual((get("--frames"), get("--spp"), get("--seed"), get("--cut-frames"), get("--ref-spp"), get("--ref-frames")),
                         ("101:103", "2", "5", "102", "16", "101,103"))
        self.assertEqual((get("--width"), get("--height")), ("512", "512"))
        self.assertEqual(Path(get("--blend")), self.blend.resolve())
        self.assertNotIn("--allow-autoexec", argv)
        self.assertNotIn("--cpu-fallback", argv)
        self.run_bridge("--allow-autoexec", "--cpu-fallback", "--frames", "1:1", out=self.tmp / "o2")
        self.assertEqual(self.flags, ())
        argv = json.loads(self.log.read_text().splitlines()[1])["argv"]
        self.assertTrue("--allow-autoexec" in argv and "--cpu-fallback" in argv)
        import generate_dataset as G                                              # the dataset driver's flags: factory startup, exit code on error
        cmd = G.blender_command("blender", "w.py", "--a", 1, flags=("--disable-autoexec",))
        self.assertEqual(cmd, ["blender", "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", "w.py", "--", "--a", "1"])
        self.assertEqual(G.blender_command("blender", "w.py")[:5], ["blender", "--background", "--factory-startup", "--python-exit-code", "1"])

    # ---- failure propagation ----
    def test_a_blender_error_is_propagated_with_its_message_and_leaves_nothing_behind(self):
        made = []
        real_mkdtemp = tempfile.mkdtemp
        with mock.patch.object(R.tempfile, "mkdtemp", lambda **kw: made.append(real_mkdtemp(**kw)) or made[-1]):
            with self.patched("error"), self.assertRaises(R.BridgeError) as cm:
                R.run(self.args("--frames", "1:2"), log=self.messages.append)
        self.assertIn("Blender pass export failed", str(cm.exception))
        self.assertIn("has no active camera at frame 1", str(cm.exception))
        self.assertIn("blender.log", str(cm.exception))
        self.assertIn("no active camera", (self.tmp / "out" / "blender.log").read_text())       # the full log is kept for the user
        self.assertTrue(made and not Path(made[0]).exists(), "an empty temporary pass folder must be removed")
        self.assertFalse(any("phase B" in m for m in self.messages), "the denoiser must not start after a failed export")

    def test_an_unexpected_blender_crash_shows_the_last_output_lines(self):
        with self.patched("crash"), self.assertRaises(R.BridgeError) as cm:
            R.run(self.args("--frames", "1:2"), log=quiet)
        self.assertIn("exit code 1", str(cm.exception))
        self.assertIn("RuntimeError: boom in the export", str(cm.exception))

    def test_exit_code_zero_without_a_finished_export_is_still_a_failure(self):
        with self.patched("silent"), self.assertRaisesRegex(R.BridgeError, "wrote no meta.json"):
            R.run(self.args("--frames", "1:2"), log=quiet)
        with self.patched("ok"), mock.patch.object(R, "passes_complete", lambda work, meta: ["frame_0001_seedA.exr"]):
            with self.assertRaisesRegex(R.BridgeError, "incomplete pass folder.*frame_0001_seedA.exr"):
                R.run(self.args("--frames", "1:2"), log=quiet)

    def test_a_hanging_blender_is_killed_at_the_timeout(self):
        t0 = time.perf_counter()
        with self.patched("hang"), self.assertRaisesRegex(R.BridgeError, r"did not finish within --timeout 2 s and was killed"):
            R.run(self.args("--frames", "1:2", "--timeout", "2"), log=quiet)
        self.assertLess(time.perf_counter() - t0, 30.0)
        pid = (self.tmp / "pid").read_text().strip()
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout if os.name == "nt" else \
            subprocess.run(["ps", "-p", pid], capture_output=True, text=True).stdout
        self.assertNotIn(pid, listing, "the Blender process must be gone")

    # ---- the .blend, the passes and the bookkeeping ----
    def test_the_blend_is_never_modified_and_a_change_is_detected(self):
        before = sha256(self.blend)
        report = self.run_bridge("--frames", "1:2")
        self.assertEqual(sha256(self.blend), before)
        self.assertEqual(self.blend.read_bytes()[:12], b"BLENDER-v503")
        self.assertEqual(R.sha256_file(self.blend), before)
        with self.patched("modify-blend"), self.assertRaisesRegex(R.BridgeError, "changed while Blender had it open"):
            R.run(self.args("--frames", "1:2", out=self.tmp / "o2"), log=quiet)

    def test_passes_are_deleted_by_default_and_kept_with_keep_passes(self):
        self.run_bridge("--frames", "1:3")
        work = Path(json.loads(self.log.read_text().splitlines()[0])["out"])
        self.assertFalse(work.exists(), "the temporary pass folder is removed after a successful run")
        self.assertTrue((self.tmp / "out" / "report.json").is_file())
        self.assertFalse((self.tmp / "out" / "passes").exists())
        self.run_bridge("--frames", "1:3", "--keep-passes", out=self.tmp / "keep")
        kept = self.tmp / "keep" / "passes"
        self.assertEqual(Path(json.loads(self.log.read_text().splitlines()[1])["out"]), kept.resolve())
        self.assertEqual(sorted(p.name for p in kept.iterdir()), ["frame_0000_seedA.exr", "frame_0001_seedA.exr", "frame_0002_seedA.exr", "meta.json"])
        self.assertIn("passes kept in", " ".join(self.messages))
        elsewhere = self.tmp / "big_drive" / "passes"
        self.run_bridge("--frames", "1:2", "--work-dir", elsewhere, out=self.tmp / "o3")
        self.assertFalse(elsewhere.exists(), "a --work-dir this run created is removed too (without --keep-passes)")
        self.run_bridge("--frames", "1:2", "--work-dir", elsewhere, "--keep-passes", out=self.tmp / "o4")
        self.assertTrue((elsewhere / "meta.json").is_file())

    def test_a_failed_denoise_keeps_the_passes_for_inspection(self):
        def failing(args, out, work, cuts, log):
            raise R.BridgeError("LuminaRT denoising failed: out of memory")
        with self.patched(denoise=False), mock.patch.object(R, "denoise_passes", failing), self.assertRaises(R.BridgeError) as cm:
            R.run(self.args("--frames", "1:2"), log=quiet)
        work = Path(json.loads(self.log.read_text().splitlines()[0])["out"])
        self.assertIn("out of memory", str(cm.exception))
        self.assertIn(f"the pass folder is kept for inspection: {work}", str(cm.exception))
        self.assertTrue((work / "meta.json").is_file())
        shutil.rmtree(work)

    def test_a_failed_preflight_check_removes_the_temporary_pass_folder_it_made(self):
        import collections
        made = []
        real_mkdtemp = tempfile.mkdtemp
        usage = collections.namedtuple("usage", "total used free")(100, 99, 1)
        with mock.patch.object(R.tempfile, "mkdtemp", lambda **kw: made.append(real_mkdtemp(**kw)) or made[-1]), \
                mock.patch.object(R.shutil, "disk_usage", lambda path: usage):
            with self.patched(), self.assertRaisesRegex(R.BridgeError, "not enough free disk space"):
                R.run(self.args("--frames", "1:50"), log=quiet)
        self.assertTrue(made and not Path(made[0]).exists(), "the empty temporary folder must not be left behind")
        self.assertFalse(self.log.exists(), "Blender must not have been started")
        self.assertGreater(R.estimate_pass_bytes(self.args("--frames", "1:10"), 512, 512), 9e7)
        self.assertAlmostEqual(R.estimate_pass_bytes(self.args("--frames", "1:10"), 1920, 1080) / R.estimate_pass_bytes(self.args("--frames", "1:10"), 512, 512), 7.91, places=1)
        self.assertGreater(R.estimate_pass_bytes(self.args("--frames", "1:10", "--ref-spp", "64", "--ref-frames", "all"), 512, 512),
                           R.estimate_pass_bytes(self.args("--frames", "1:10"), 512, 512))
        self.assertIsNone(R.estimate_pass_bytes(self.args(), 512, 512))                      # the scene's own frame range is unknown here

    def test_camera_changes_join_the_explicit_cuts_and_every_number_is_a_blender_frame(self):
        self.assertEqual(R.merge_cuts([9, 17], [5, 9]), [5, 9, 17])
        self.assertEqual(R.merge_cuts([], []), [])
        report = self.run_bridge("--frames", "3:7", "--cut-frames", "4", FAKE_AUTOCUTS="[5]", mode="ok", denoise=True)
        self.assertEqual(self.denoised_cuts, [4, 5])                             # passed on as Blender frame numbers
        self.assertEqual(report["bridge"]["cut_frames_requested"], [4])
        self.assertEqual(report["bridge"]["cut_frames_auto_camera_change"], [5])
        self.assertEqual(report["bridge"]["cut_frames_used"], [4, 5])
        self.assertEqual(report["bridge"]["blender_frames"], [3, 4, 5, 6, 7])
        self.assertEqual(report["bridge"]["blend_unchanged"], True)
        self.assertEqual(len(report["bridge"]["blend_sha256_before"]), 64)
        self.assertEqual(report["bridge"]["export_warnings"], ["a warning from the export"])
        self.assertTrue(any("a warning from the export" in m for m in self.messages))
        self.assertEqual(json.loads((self.tmp / "out" / "report.json").read_text())["bridge"]["preset"], "512")

    # ---- Ctrl-C ----
    def interrupted_bridge(self, mode, *extra, out=None, child_pid="pid", denoise=True):
        """Run the bridge on the stand-in with a Ctrl-C fired once the child process (its pid file `child_pid`) runs -> the KeyboardInterrupt."""
        pid_file = self.tmp / child_pid
        pid_file.unlink(missing_ok=True)
        t0 = time.perf_counter()
        with self.patched(mode, denoise):
            interrupter = self.interrupt_when(pid_file)
            with self.assertRaises(KeyboardInterrupt) as cm:
                R.run(self.args("--frames", "1:2", "--timeout", "120", *extra, out=out), log=self.messages.append)
            interrupter.join(10)
        self.assertLess(time.perf_counter() - t0, 30.0, "Ctrl-C must be delivered promptly")
        self.assertProcessGone(pid_file.read_text())
        return cm.exception

    def last_work_dir(self):
        return Path(json.loads(self.log.read_text().splitlines()[-1])["out"])

    def test_ctrl_c_in_the_export_stops_blender_and_removes_the_temporary_pass_folder(self):
        exc = self.interrupted_bridge("hang-after-frames")
        self.assertFalse(self.last_work_dir().exists(), "the temporary pass folder, with its frames and a partial frame, is gone")
        self.assertTrue(any("removed" in n for n in getattr(exc, "__notes__", [])), getattr(exc, "__notes__", None))
        self.assertTrue((self.tmp / "out" / "blender.log").is_file(), "the log of the interrupted run stays")
        self.assertFalse((self.tmp / "out" / "report.json").exists())
        # --keep-passes does not keep an UNFINISHED export (meta.json is written last): its partial frames are useless and would block a re-run
        self.interrupted_bridge("hang-after-frames", "--keep-passes", out=self.tmp / "keep")
        self.assertFalse((self.tmp / "keep" / "passes").exists())

    def test_ctrl_c_never_removes_a_users_own_work_dir_only_the_pass_files_in_it(self):
        work = self.tmp / "mywork"
        work.mkdir()
        exc = self.interrupted_bridge("hang-after-frames", "--work-dir", work)
        self.assertTrue(work.is_dir(), "the user's own folder stays")
        self.assertEqual(list(work.iterdir()), [], "... without the pass files this run put into it")
        self.assertTrue(any("yours" in n for n in exc.__notes__), exc.__notes__)
        fresh = self.tmp / "fresh_work"                                          # a --work-dir this run created is a temporary folder like the others
        self.interrupted_bridge("hang-after-frames", "--work-dir", fresh, out=self.tmp / "o2")
        self.assertFalse(fresh.exists())

    def test_ctrl_c_while_denoising_keeps_the_finished_passes_only_with_keep_passes(self):
        sleeper = self.sleeper("denoise_sleeper.py")
        pid_file = self.tmp / "denoise.pid"

        def blocking_denoise(args, out, work, cuts, log):                        # phase B: the denoiser process, which never finishes
            R.run_logged([sys.executable, str(sleeper), str(pid_file)], timeout=120, log_path=out / "denoise.log")
        with mock.patch.object(R, "denoise_passes", blocking_denoise):
            exc = self.interrupted_bridge("ok", child_pid="denoise.pid", denoise=False)
            self.assertFalse(self.last_work_dir().exists(), "without --keep-passes even finished passes are temporary")
            self.assertTrue(any("removed" in n for n in exc.__notes__), exc.__notes__)
            self.messages.clear()
            exc = self.interrupted_bridge("ok", "--keep-passes", out=self.tmp / "keep", child_pid="denoise.pid", denoise=False)
        kept = self.tmp / "keep" / "passes"
        self.assertEqual(sorted(p.name for p in kept.iterdir()), ["frame_0000_seedA.exr", "frame_0001_seedA.exr", "meta.json"])
        self.assertTrue(any("kept" in n for n in exc.__notes__), exc.__notes__)
        self.assertIn("passes kept in", " ".join(self.messages))

    def test_ctrl_c_on_the_command_line_ends_with_one_line_and_exit_code_130(self):
        (self.tmp / "pid").unlink(missing_ok=True)
        stderr = io.StringIO()
        with self.patched("hang-after-frames"):
            interrupter = self.interrupt_when(self.tmp / "pid")
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                R.main(["--blend", str(self.blend), "--output", str(self.tmp / "out"), "--blender", sys.executable, "--frames", "1:2", "--timeout", "120"])
            interrupter.join(10)
        self.assertEqual(cm.exception.code, 130)
        lines = stderr.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("interrupted (Ctrl-C)", lines[0])
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertProcessGone((self.tmp / "pid").read_text())


# --------------------------------------------------------------------------- #
# the bridge end to end with a stand-in Blender, the real denoiser process on the GPU
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_GPU and ONNX["720p"].exists(), NEED_GPU + " and checkpoints/luminart_720p_fp16.onnx")
class TestBridgeEndToEnd(unittest.TestCase):
    def test_passes_from_a_stand_in_blender_are_denoised_in_a_separate_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            blend = tmp / "scene.blend"
            blend.write_bytes(b"BLENDER-v503" + os.urandom(64))
            fake = tmp / "fake_blender.py"
            fake.write_text(FAKE_BLENDER)
            before = sha256(blend)
            src = copy_real(tmp / "src", range(8))
            env = {"FAKE_MODE": "ok", "FAKE_LOG": str(tmp / "fake.log"), "FAKE_SRC": str(src), "FAKE_PIDFILE": str(tmp / "pid"), "FAKE_AUTOCUTS": "[]"}
            args = R.parse_args(["--blend", str(blend), "--output", str(tmp / "out"), "--blender", sys.executable, "--frames", "10:14", "--cut-frames", "12",
                                 "--save-compare", "--keep-passes"])
            commands = []

            def fake_command(blender, script, *script_args, flags=()):
                commands.append(flags)
                return [sys.executable, str(fake), *map(str, script_args)]
            messages = []
            with mock.patch.dict(os.environ, env), mock.patch.object(R, "blender_command", fake_command):
                report = R.run(args, log=messages.append)
            out = tmp / "out"
            self.assertEqual(sha256(blend), before)
            self.assertEqual(report["frame_numbers"], [10, 11, 12, 13, 14])
            self.assertEqual(report["history_resets"], [{"frame": 12, "reason": "cut"}])
            self.assertEqual(report["frames_using_history"], [11, 13, 14])
            self.assertEqual(report["bridge"]["cut_frames_used"], [12])
            self.assertEqual(report["nan_inf"]["nonfinite_values_in_written_exr"], 0)
            self.assertGreater(report["vram_gb"]["process_gb"], 0.3)             # the per-process WDDM counter (this process only), not the whole device
            self.assertLess(report["vram_gb"]["process_gb"], report["vram_gb"]["device_total_gb"])
            for label in range(10, 15):
                arr = read_exr(out / f"denoised_{label:04d}.exr")
                self.assertTrue(arr.shape == (512, 512, 3) and arr.dtype == np.float32 and bool(np.isfinite(arr).all()), label)
                self.assertTrue((out / f"denoised_{label:04d}.png").is_file() and (out / f"compare_{label:04d}.png").is_file())
            self.assertTrue((out / "compare.gif").is_file() or (out / "compare.mp4").is_file())
            self.assertTrue((out / "passes" / "meta.json").is_file() and (out / "blender.log").is_file() and (out / "denoise.log").is_file())
            self.assertIn("phase A done", " ".join(messages))
            self.assertTrue(any("done in" in m for m in messages))
            self.assertEqual(S.read_sequence(out / "passes").labels, [10, 11, 12, 13, 14])     # the kept passes are a valid input
            # the denoiser process failing (here: wrong size for the graph) is reported with its message and keeps the passes
            args = R.parse_args(["--blend", str(blend), "--output", str(tmp / "out2"), "--blender", sys.executable, "--frames", "1:2", "--res", "720p",
                                 "--work-dir", str(tmp / "failed_passes")])
            with mock.patch.dict(os.environ, env), mock.patch.object(R, "blender_command", fake_command), self.assertRaises(R.BridgeError) as cm:
                R.run(args, log=quiet)
            self.assertIn("LuminaRT denoising failed", str(cm.exception))
            self.assertIn("never resized", str(cm.exception))
            self.assertIn("use  --onnx 512", str(cm.exception))
            self.assertIn("the pass folder is kept for inspection", str(cm.exception))


# --------------------------------------------------------------------------- #
# real Blender: scenes the network has never seen
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_BLENDER, NEED_BLENDER)
class TestBlenderIntegration(unittest.TestCase):
    """Builds new scenes with tests/make_unseen_scene.py and runs scripts/render_and_denoise.py on them as a user would."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="luminart_blender_test_")
        cls.tmp = Path(cls._tmp.name)
        cls.scenes = {}
        cls.exports = {}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        torch.cuda.empty_cache()

    @classmethod
    def scene(cls, variant):
        if variant not in cls.scenes:
            path = cls.tmp / f"{variant}.blend"
            done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(ROOT / "tests" / "make_unseen_scene.py"),
                                   "--", "--out", str(path), "--variant", variant, "--frames", "24"], capture_output=True, text=True, timeout=300)
            assert done.returncode == 0 and path.is_file(), done.stdout[-1500:] + done.stderr[-1500:]
            cls.scenes[variant] = path
        return cls.scenes[variant]

    def bridge(self, blend, out, *extra, expect=0):
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_and_denoise.py"), "--blend", str(blend), "--output", str(out), "--blender", BLENDER,
                               *map(str, extra)], capture_output=True, text=True, timeout=1500)
        self.assertEqual(done.returncode, expect, done.stdout[-2500:] + done.stderr[-2500:])
        return done

    @classmethod
    def exported(cls, variant):
        """Phase A alone (what the bridge runs first): the export script in headless Blender on a scene variant, one 512x512 1-SPP frame
        -> (meta.json as a dict, the folder with the passes). Cached per variant."""
        if variant not in cls.exports:
            blend, out = cls.scene(variant), cls.tmp / f"export_{variant}"
            before = sha256(blend)
            done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(ROOT / "scripts" / "blender_export_passes.py"),
                                   "--", "--blend", str(blend), "--out", str(out), "--width", "512", "--height", "512", "--frames", "1:1"],
                                  capture_output=True, text=True, timeout=600)
            assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
            assert sha256(blend) == before, "the export must never write the .blend"
            cls.exports[variant] = (json.loads((out / "meta.json").read_text()), out)
        return cls.exports[variant]

    def test_the_bridge_reproduces_the_dataset_passes_and_rotations_of_a_dataset_scene(self):
        """Scene 1019 (val seq_0019) rebuilt by the generator, saved as a .blend and exported by the BRIDGE: every G-buffer of all 8 frames is
        bit-identical to the stored dataset, and so is camera_world_to_view (the same view_rotation function)."""
        blend = self.tmp / "val1019.blend"
        code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, r'%s'); import bpy, generate_scenes as g; g.build_scene(1019, 8, 512); "   # (Blender's Python would drop a .pyc into data_gen/)
                "bpy.ops.wm.save_as_mainfile(filepath=r'%s')" % (ROOT / "data_gen", blend))
        done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", code], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        before = sha256(blend)
        out = self.tmp / "val1019_out"
        self.bridge(blend, out, "--frames", "1:8", "--keep-passes")
        self.assertEqual(sha256(blend), before)
        meta, stored = json.loads((out / "passes" / "meta.json").read_text()), json.loads((SEQ19 / "meta.json").read_text())
        np.testing.assert_allclose(np.array(meta["camera_world_to_view"]), np.array(stored["camera_world_to_view"]), rtol=0, atol=1e-9)
        self.assertEqual((meta["passes"], meta["vector_convention"], meta["normal_convention"]), (stored["passes"], stored["vector_convention"], stored["normal_convention"]))
        self.assertEqual(meta["blender_frames"], list(range(1, 9)))
        for t in range(8):
            ours, theirs = load_exr(out / "passes" / f"frame_{t:04d}_seedA.exr"), load_exr(SEQ19 / f"frame_{t:04d}_seedA.exr")
            for key in ("albedo", "normal", "depth", "vector", "env"):
                self.assertTrue(np.array_equal(ours[key], theirs[key]), f"frame {t} {key}")
            self.assertAlmostEqual(float(ours["noisy"].mean()), float(theirs["noisy"].mean()), delta=0.05 * float(theirs["noisy"].mean()))
            self.assertEqual(sorted(load_exr_channels_names(out / "passes" / f"frame_{t:04d}_seedA.exr")), sorted(load_exr_channels_names(SEQ19 / f"frame_{t:04d}_seedA.exr")))

    def test_unseen_scene_single_frame_still(self):
        blend = self.scene("main")
        before = sha256(blend)
        out = self.tmp / "still"
        done = self.bridge(blend, out, "--frames", "1:1", "--res", "512", "--spp", "1", "--ref-spp", "64", "--save-compare", "--keep-passes")
        self.assertEqual(sha256(blend), before, "the user's .blend must stay byte-identical")
        rep = json.loads((out / "report.json").read_text())
        self.assertEqual((rep["frames"], rep["frame_numbers"], rep["mode"]), (1, [1], "single frame (no history)"))
        self.assertTrue(rep["bridge"]["blend_unchanged"] and rep["bridge"]["blend_sha256_before"] == before)
        self.assertEqual(rep["nan_inf"]["nonfinite_values_in_written_exr"], 0)
        arr = read_exr(out / "denoised_0001.exr")
        self.assertTrue(arr.shape == (512, 512, 3) and arr.dtype == np.float32 and bool(np.isfinite(arr).all()))
        self.assertTrue((out / "denoised_0001.png").is_file() and (out / "compare_0001.png").is_file())
        self.assertIn("aspect ratio 1.778", done.stdout)                         # the 1280x720 scene was rendered square: reported
        self.assertTrue(any("motion blur was on" in w for w in rep["bridge"]["export_warnings"]))
        m = rep["metrics"]
        self.assertEqual(m["frames_scored"], 1)
        self.assertGreater(m["denoised"]["psnr"], m["noisy"]["psnr"] + 3.0, m)
        self.assertEqual(rep["bridge"]["scene_before"]["resolution"], [1280, 720, 100])
        passes = load_exr(out / "passes" / "frame_0000_seedA.exr")               # the pass contract on the exported file
        self.assertEqual(passes["noisy"].shape, (512, 512, 3))
        self.assertTrue(all(bool(np.isfinite(v).all()) for v in passes.values()))
        self.assertEqual(float(passes["albedo"][..., :].min()), 0.0)             # the pure-black cube and the sky: albedo exactly 0
        self.assertGreater(float((passes["depth"][..., 0] > 1e9).mean()), 0.1)   # a visible world background (far depth)
        self.assertGreater(float(passes["noisy"].max()), 5.0)                    # the emissive panel / bright sky

    def test_unseen_scene_sixteen_frame_animation_with_a_cut_and_references(self):
        blend = self.scene("main")
        before = sha256(blend)
        out = self.tmp / "anim"
        self.bridge(blend, out, "--frames", "1:16", "--res", "512", "--spp", "1", "--cut-frames", "9", "--ref-spp", "64", "--ref-frames", "1,9,16",
                    "--save-compare", "--keep-passes")
        self.assertEqual(sha256(blend), before)
        rep = json.loads((out / "report.json").read_text())
        self.assertEqual((rep["frames"], rep["frame_numbers"]), (16, list(range(1, 17))))
        self.assertEqual(rep["cut_frames"], {"frame_numbers": [9], "file_indices": [8]})      # Blender frame 9 is file 8
        self.assertEqual(rep["history_resets"], [{"frame": 9, "reason": "cut"}])
        self.assertEqual(rep["frames_using_history"], [f for f in range(2, 17) if f != 9])
        self.assertEqual(rep["nan_inf"]["nonfinite_values_in_written_exr"], 0)
        self.assertEqual(rep["bridge"]["reference_blender_frames"], [1, 9, 16])
        self.assertEqual(rep["metrics"]["frames_scored"], 3)
        self.assertGreater(rep["metrics"]["denoised"]["psnr"], rep["metrics"]["noisy"]["psnr"] + 3.0)
        for label in range(1, 17):
            arr = read_exr(out / f"denoised_{label:04d}.exr")
            self.assertTrue(arr.shape == (512, 512, 3) and arr.dtype == np.float32 and bool(np.isfinite(arr).all()), label)
        self.assertTrue((out / "compare.gif").is_file() or (out / "compare.mp4").is_file())
        for frame in (1, 9):                                                     # the motion-vector convention of the exported passes (mvcheck.py)
            done = subprocess.run([sys.executable, str(ROOT / "data_gen" / "mvcheck.py"), str(out / "passes"), "--frame", str(frame)], capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stdout[-800:])
        read = S.read_sequence(out / "passes")                                   # and the pass contract itself
        self.assertEqual((read.n, read.width, read.height), (16, 512, 512))
        self.assertEqual([i for i, r in enumerate(read.refs) if r], [0, 8, 15])

    def test_the_export_refuses_a_folder_that_already_holds_an_export(self):
        """render_to() skips files that exist, so stale frames from an earlier run would be mixed into a new export without this check."""
        blend = self.scene("main")
        stale = self.tmp / "stale"
        stale.mkdir()
        (stale / "frame_0000_seedA.exr").write_bytes(b"old")
        done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                               str(ROOT / "scripts" / "blender_export_passes.py"), "--", "--blend", str(blend), "--out", str(stale), "--width", "512",
                               "--height", "512", "--frames", "1:1"], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 2, done.stdout[-800:] + done.stderr[-800:])
        self.assertIn("already holds an export", done.stderr)
        self.assertEqual((stale / "frame_0000_seedA.exr").read_bytes(), b"old")
        self.assertEqual(sorted(p.name for p in stale.iterdir()), ["frame_0000_seedA.exr"])

    def test_a_scene_without_a_camera_fails_loudly_and_names_the_fix(self):
        blend = self.scene("no-camera")
        before = sha256(blend)
        done = self.bridge(blend, self.tmp / "nocam", "--frames", "1:2", expect=1)
        self.assertIn("has no active camera at frame 1", done.stderr)
        self.assertIn("Scene Properties > Camera", done.stderr)
        self.assertEqual(sha256(blend), before)
        self.assertEqual([p.name for p in (self.tmp / "nocam").iterdir()], ["blender.log"], "no half-written outputs")

    def test_an_existing_compositor_tree_is_bypassed_and_all_required_passes_are_exported(self):
        blend = self.scene("compositor")
        out = self.tmp / "comp"
        self.bridge(blend, out, "--frames", "1:2", "--keep-passes")
        rep = json.loads((out / "report.json").read_text())
        self.assertTrue(any("compositor tree" in w and "bypassed" in w for w in rep["bridge"]["export_warnings"]))
        self.assertEqual(rep["bridge"]["scene_before"]["compositor_nodes"], 3)
        passes = load_exr(out / "passes" / "frame_0000_seedA.exr")
        sky = passes["depth"][..., 0] > 1e9
        self.assertGreater(int(sky.sum()), 1000)
        # the tree inverts the image; a raw export has Combined == Environment on the sky, an inverted one would not
        self.assertTrue(np.array_equal(passes["noisy"][sky], passes["env"][sky]))
        _, _, channels = inspect_exr(out / "passes" / "frame_0000_seedA.exr")
        self.assertTrue(set(REQUIRED_CHANNELS) <= channels)

    def test_a_dotted_view_layer_name_and_extra_view_layers_do_not_break_the_passes(self):
        blend = self.scene("layers")
        out = self.tmp / "layers"
        self.bridge(blend, out, "--frames", "1:2", "--keep-passes")
        rep = json.loads((out / "report.json").read_text())
        self.assertTrue(any("2 view layers" in w for w in rep["bridge"]["export_warnings"]))
        self.assertEqual(rep["bridge"]["scene_before"]["view_layers"], ["My.Layer", "Layer.001"])
        names = load_exr_channels_names(out / "passes" / "frame_0000_seedA.exr")
        self.assertIn("ViewLayer.Combined.R", names)                             # the layer was named ViewLayer: the loaders split at the first dot
        self.assertEqual(S.read_sequence(out / "passes").n, 2)

    def test_a_view_layer_sample_override_cannot_change_the_samples_per_pixel(self):
        """Cycles renders a view layer whose `samples` is non-zero with that many samples instead of the scene's, which would silently turn the
        1-SPP input and the --ref-spp reference into 16-SPP renders; Cycles records the samples it used in every EXR header."""
        blend = self.scene("layer-samples")
        out = self.tmp / "layer_samples"
        self.bridge(blend, out, "--frames", "1:1", "--ref-spp", "4", "--keep-passes")
        rep = json.loads((out / "report.json").read_text())
        self.assertTrue(any("overrides the render samples" in w for w in rep["bridge"]["export_warnings"]), rep["bridge"]["export_warnings"])
        for name, spp in (("frame_0000_seedA.exr", 1), ("frame_0000_ref.exr", 4)):
            header = OpenEXR.File(str(out / "passes" / name), header_only=True).parts[0].header
            self.assertEqual(int(header["cycles.ViewLayer.samples"]), spp, name)

    def test_a_camera_switch_on_the_timeline_becomes_a_cut(self):
        blend = self.scene("two-cameras")
        out = self.tmp / "cams"
        self.bridge(blend, out, "--frames", "3:7", "--cut-frames", "4")
        rep = json.loads((out / "report.json").read_text())
        self.assertEqual(rep["bridge"]["cut_frames_auto_camera_change"], [5])
        self.assertEqual(rep["bridge"]["cut_frames_used"], [4, 5])
        self.assertEqual(rep["frame_numbers"], [3, 4, 5, 6, 7])                  # Blender frames 3..7 are files 0..4
        self.assertEqual(rep["history_resets"], [{"frame": 4, "reason": "cut"}, {"frame": 5, "reason": "camera_change"}])    # explicit, then detected
        self.assertEqual(rep["frames_using_history"], [6, 7])
        done = self.bridge(blend, self.tmp / "cams2", "--frames", "3:7", "--cut-frames", "20", expect=1)
        self.assertIn("outside --frames 3:7", done.stderr)

    # ---- settings the export warns about or neutralises ----
    def test_a_clean_scene_exports_without_warnings_and_records_its_linear_rec709_working_space(self):
        meta, out = self.exported("plain")
        original = meta["export"]["original"]
        self.assertEqual((meta["working_space"], original["working_space"], original["pixel_aspect"]), ("Linear Rec.709", "Linear Rec.709", [1.0, 1.0]))
        self.assertEqual(meta["export"]["warnings"], [], "no spurious warning (a view layer's own Freestyle switch is on by default; the scene's is off)")
        header = OpenEXR.File(str(out / "frame_0000_seedA.exr"), header_only=True).parts[0].header
        self.assertEqual(header["colorInteropID"], "lin_rec709_scene")           # the space Cycles itself wrote into the pass

    def test_non_square_pixels_are_reset_to_square_with_a_warning(self):
        plain_meta, plain_out = self.exported("plain")
        meta, out = self.exported("pixel-aspect")
        self.assertEqual(meta["export"]["original"]["pixel_aspect"], [2.0, 1.0])
        self.assertEqual(len(meta["export"]["warnings"]), 1, meta["export"]["warnings"])
        self.assertIn("pixel aspect ratio was 2 : 1", meta["export"]["warnings"][0])
        self.assertIn("reset to 1 : 1", meta["export"]["warnings"][0])
        a, b = load_exr(out / "frame_0000_seedA.exr"), load_exr(plain_out / "frame_0000_seedA.exr")
        for key in ("depth", "normal", "vector", "albedo", "env"):              # identical to a square-pixel render of the same scene: the aspect was neutralised
            self.assertTrue(np.array_equal(a[key], b[key]), f"{key} differs from the square-pixel scene")

    def test_a_working_space_other_than_linear_rec709_is_recorded_and_warned_not_converted(self):
        blend = self.scene("working-space")
        before = sha256(blend)
        out = self.tmp / "acescg"
        self.bridge(blend, out, "--frames", "1:1", "--keep-passes")
        self.assertEqual(sha256(blend), before)
        meta = json.loads((out / "passes" / "meta.json").read_text())
        self.assertEqual((meta["working_space"], meta["export"]["original"]["working_space"]), ("ACEScg", "ACEScg"))
        header = OpenEXR.File(str(out / "passes" / "frame_0000_seedA.exr"), header_only=True).parts[0].header
        self.assertEqual(header["colorInteropID"], "lin_ap1_scene")              # what Cycles itself wrote: the detection is not guesswork
        warnings = [w for w in meta["export"]["warnings"] if "working space" in w]
        self.assertEqual(len(warnings), 1, meta["export"]["warnings"])
        self.assertIn("'ACEScg'", warnings[0])
        self.assertIn("nothing is converted", warnings[0])
        rep = json.loads((out / "report.json").read_text())                      # ... and it reaches the report of the denoiser and the bridge
        self.assertEqual(rep["working_space"], "ACEScg")
        self.assertEqual([w for w in rep["bridge"]["export_warnings"] if "working space" in w], warnings)
        self.assertTrue(any("working space" in n and "ACEScg" in n for n in rep["notes"]), rep["notes"])
        arr = read_exr(out / "denoised_0001.exr")
        self.assertTrue(arr.shape == (512, 512, 3) and bool(np.isfinite(arr).all()), "warned about, not refused: the frame is denoised")

    def test_freestyle_and_non_perspective_cameras_are_warned_about_once_each(self):
        for variant, needles in (("freestyle", ("Freestyle", "soften")), ("ortho-camera", ("ORTHO", "orthographic", "perspective")),
                                 ("pano-camera", ("PANO", "panoramic", "perspective"))):
            with self.subTest(variant):
                meta, _ = self.exported(variant)
                warnings = meta["export"]["warnings"]
                self.assertEqual(len(warnings), 1, warnings)                     # only its own warning: no cross-talk between the three settings
                for needle in needles:
                    self.assertIn(needle, warnings[0])
                self.assertIn("nothing is changed", warnings[0])
                self.assertEqual(meta["working_space"], "Linear Rec.709")

    def test_a_real_export_leaves_no_bytecode_in_the_repositorys_data_gen(self):
        """Blender's embedded Python ignores PYTHONDONTWRITEBYTECODE: unless the exporter says sys.dont_write_bytecode itself, every export drops
        cpython-3xx .pyc files of data_gen/generate_scenes and render_sequence next to the helpers. The export runs from a copy of scripts/ and data_gen/
        without any __pycache__: a valid .pyc already in the real repository would be read, not rewritten, and would hide a regression."""
        copy = self.tmp / "bytecode_repo"
        for sub in ("scripts", "data_gen"):
            shutil.copytree(ROOT / sub, copy / sub, ignore=shutil.ignore_patterns("__pycache__"))
        done = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(copy / "scripts" / "blender_export_passes.py"),
                               "--", "--blend", str(self.scene("main")), "--out", str(self.tmp / "bytecode"), "--width", "512", "--height", "512", "--frames", "1:1"],
                              capture_output=True, text=True, timeout=600, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        self.assertTrue((self.tmp / "bytecode" / "frame_0000_seedA.exr").is_file(), "the export ran from the copy and produced its frame")
        self.assertEqual(sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*.pyc")), [], "the export must not write any .pyc next to data_gen's helpers")


def load_exr_channels_names(path):
    return [ch.name for part in OpenEXR.File(str(path), header_only=True).parts for ch in part.header["channels"]]


if __name__ == "__main__":
    unittest.main(verbosity=2)
