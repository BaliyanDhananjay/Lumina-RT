"""Phase 5 tests: the ONNX Runtime denoiser engine on real validation data, the viewer's pixel code and playback logic, and the viewer's
scripted self-test (hidden window).

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_phase5.py
Needs a CUDA GPU, checkpoints/best_v2.pt, checkpoints/luminart_512_{fp16,fp32}.onnx (src/export_onnx.py --only 512) and dataset/val.
Manual end-to-end commands:
    RT\\Scripts\\python.exe runtime\\denoiser_engine.py --smoke --sequences all     # all 20 sequences vs best_v2.pt (26.96 dB / 0.644)
    RT\\Scripts\\python.exe runtime\\viewer.py --selftest --screenshot out.png       # the real GUI in a hidden window
"""
import argparse
import subprocess
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch  # before onnxruntime
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))
import denoiser_engine as D  # noqa: E402
import train as T  # noqa: E402
import viewer as V  # noqa: E402
from dataset import LuminaDataset, log_demod  # noqa: E402
from losses import LuminaLoss  # noqa: E402
from model import LuminaRTNet  # noqa: E402
from warping import warp  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
EPS = CFG["data"]["epsilon"]
VAL = {p.name: p for p in D.list_sequences()}                    # the validation sequences under data.dataset_dir of the config
SEQ19 = VAL.get("seq_0019")
ONNX = D.DEFAULT_ONNX
HAVE = torch.cuda.is_available() and ONNX.exists() and SEQ19 is not None and (ROOT / "checkpoints" / "best_v2.pt").exists()
NEED = "needs CUDA, checkpoints/best_v2.pt, checkpoints/luminart_512_fp16.onnx and dataset/val/seq_0019"


@unittest.skipUnless(HAVE, NEED)
class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = D.DenoiserEngine()
        cls.seq = D.Sequence(SEQ19, with_ref=True, with_b=True).load_all()
        cls.sample = LuminaDataset("val").load(19)

    @classmethod
    def tearDownClass(cls):
        del cls.engine, cls.seq, cls.sample                                  # free the ORT session and PyTorch's cache before the next
        torch.cuda.empty_cache()                                             # classes start GPU processes of their own

    def setUp(self):
        self.engine.set_temporal(True)
        self.engine.reset_history()

    def test_cuda_provider_is_active_and_the_defaults(self):
        self.assertEqual(self.engine.providers[0], "CUDAExecutionProvider")
        self.assertEqual((self.engine.graph_size, self.engine.path.name), ((512, 512), "luminart_512_fp16.onnx"))
        self.assertEqual((self.seq.n, self.seq.name), (8, "seq_0019"))

    def test_frame_loader_equals_the_training_dataset_bit_for_bit(self):
        s = self.sample
        for t in (0, 3, 7):
            fr = self.seq.frame(t)
            for ours, theirs in ((fr.albedo, s["albedo"][t]), (fr.normal, s["normal"][t]), (fr.depth, s["depth"][t]),
                                 (fr.flow, s["flow"][t]), (fr.ref, s["refs"][t])):
                self.assertTrue(torch.equal(ours, theirs), f"frame {t}")
            for noisy, key in ((fr.noisy, "noisy_a"), (fr.noisy_b, "noisy_b")):
                log, guard = log_demod(noisy, fr.albedo, EPS)            # the engine's demodulation function, on the CPU
                self.assertTrue(torch.equal(log, s[key][t]), f"{key} frame {t}")
            self.assertTrue(torch.equal(log_demod(fr.noisy, fr.albedo, EPS)[1], s["guard"][t]))
        self.assertEqual(float(self.seq.frame(0, "B").noisy.sum()), float(self.seq.frame(0).noisy_b.sum()))    # seed B selects noisy_b

    def test_network_input_matches_the_training_pipeline(self):
        """After every denoise() the persistent ORT input buffer holds exactly what train.unroll would feed the network."""
        s = self.sample
        batch = {k: s[k][None].cuda() for k in ("depth", "normal", "flow")}
        masks = T.frame_masks(batch)
        prev = None
        for t in range(8):
            res = self.engine.denoise(self.seq.frame(t))
            x = self.engine._x.float()
            noisy = s["noisy_a"][t][None].cuda()
            hist = noisy if t == 0 else warp(prev.log[None], batch["flow"][:, t])
            mask = torch.zeros_like(batch["depth"][:, 0]) if t == 0 else masks[t]
            want = T.model_input(noisy, hist, mask, batch["normal"][:, t], batch["depth"][:, t], s["albedo"][t][None].cuda())
            self.assertEqual(tuple(x.shape), (1, 14, 512, 512))
            self.assertTrue(torch.equal(x[:, 6:], want.half().float()[:, 6:]), f"mask / normal / depth / albedo channels, frame {t}")    # exact
            torch.testing.assert_close(x[:, :6], want.half().float()[:, :6], rtol=2e-3, atol=2e-3)     # log1p on GPU vs CPU: within one fp16 step
            if t == 0:
                self.assertTrue(torch.equal(x[:, 3:6], x[:, 0:3]) and float(x[:, 6].abs().max()) == 0.0)   # history = own noisy input, mask 0
            prev = res

    def test_history_reset_and_spatial_only_conventions(self):
        e, seq = self.engine, self.seq
        r0 = e.denoise(seq.frame(0))
        self.assertEqual((r0.history_used, r0.history_reset), (False, "start"))
        r1 = e.denoise(seq.frame(1))
        self.assertEqual((r1.history_used, r1.history_reset), (True, None))
        self.assertGreater(float(r1.mask.mean()), 0.1)
        e.reset_history()                                           # explicit reset: frame 4 is denoised like a first frame ...
        r4 = e.denoise(seq.frame(4))
        self.assertEqual((r4.history_used, r4.history_reset), (False, "start"))
        e.set_temporal(False)                                       # ... which is exactly what Spatial-Only does at every frame
        s3 = e.denoise(seq.frame(4))
        self.assertEqual((s3.history_used, s3.history_reset), (False, "spatial-only"))
        torch.testing.assert_close(s3.log, r4.log, rtol=0, atol=1e-3)
        e.set_temporal(True)
        e.denoise(seq.frame(0))
        skip = e.denoise(seq.frame(5))                              # a skipped / sought frame: the flow would not match the stored history
        self.assertEqual((skip.history_used, skip.history_reset), (False, "discontinuity"))
        other = D.Sequence(VAL["seq_0000"], with_ref=False)
        e.denoise(seq.frame(6))
        sw = e.denoise(replace(other.frame(7), index=7))            # another sequence: never reuse this one's history
        self.assertEqual((sw.history_used, sw.history_reset), (False, "discontinuity"))

    def test_zero_nan_inf_and_stage_timings(self):
        for temporal in (True, False):
            self.engine.set_temporal(temporal)
            for t in range(8):
                res = self.engine.denoise(self.seq.frame(t))
                for tensor in (res.linear, res.log, res.mask):
                    self.assertTrue(bool(torch.isfinite(tensor).all()), f"temporal={temporal} frame {t}")
                tm = res.timings
                self.assertEqual(set(tm), set(D.STAGES) | {"total"})
                self.assertGreater(tm["denoise"], 0.5)
                self.assertTrue(all(tm[k] > 0.0 for k in D.STAGES), tm)                 # every stage is timed (a missing one would be 0)
                self.assertAlmostEqual(sum(tm[k] for k in D.STAGES), tm["total"], delta=0.5)
        snap = self.engine.vram_snapshot()
        self.assertGreater(snap["device_total_gb"], 5.0)
        self.assertGreater(snap["device_used_gb"], 0.2)

    def test_psnr_ssim_match_the_pytorch_best_v2_model(self):
        """The engine (out-of-graph pipeline + ORT FP16) scored like train.validate equals the PyTorch model on the same sequence."""
        res = D.evaluate(self.engine, [SEQ19], log=lambda *a, **k: None)
        state = torch.load(ROOT / "checkpoints" / "best_v2.pt", map_location="cpu", weights_only=True)
        model = LuminaRTNet.from_config(state["model_cfg"])
        model.load_state_dict(state["model"])
        ds = LuminaDataset("val")
        ds.dirs = ds.dirs[19:20]
        loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=0)
        metrics, rows = T.validate(model.cuda().eval(), LuminaLoss.from_config(CFG["training"]), loader, torch.device("cuda"), EPS, 4, True, {0}, (0, 7))
        want = metrics["variants"]
        for ours, theirs in (("full", "full"), ("spatial", "spatial"), ("noisy", "noisy")):
            self.assertAlmostEqual(res[ours]["psnr"], want[theirs]["psnr"], delta=0.02, msg=ours)
            self.assertAlmostEqual(res[ours]["ssim"], want[theirs]["ssim"], delta=0.002, msg=ours)
        f7 = next(r for r in res["full"]["rows"] if r["frame"] == 7 and r["seed"] == "A")["psnr"]
        self.assertAlmostEqual(f7, next(r for r in rows if r["key"] == (0, 7))["psnr"][1], delta=0.02)    # the seq_0019 frame 7 number (24.00 dB)
        self.assertEqual(res["nonfinite"], 0)

    def test_upload_is_inputs_only_from_pinned_memory_and_the_precision_label(self):
        fr = self.seq.frame(2)
        self.assertTrue(all(getattr(fr, k).is_pinned() for k in (*D.INPUT_FIELDS, "ref", "noisy_b")))   # the cache is page-locked
        res = self.engine.denoise(fr)
        self.assertTrue(all(getattr(res.inputs, k).is_cuda for k in D.INPUT_FIELDS))
        self.assertIsNone(res.inputs.ref)                                    # the reference and the second seed are never uploaded
        self.assertIsNone(res.inputs.noisy_b)
        self.assertEqual(self.engine.precision, "FP16")

    def test_fp32_io_graph_does_not_alias_its_output_buffer(self):
        path = ROOT / "checkpoints" / "luminart_512_fp32.onnx"
        if not path.exists():
            self.skipTest("luminart_512_fp32.onnx not exported")
        e = D.DenoiserEngine(path)
        self.assertEqual(e.precision, "FP32")
        r0 = e.denoise(self.seq.frame(0))
        log0 = r0.log.clone()
        e.denoise(self.seq.frame(1))                                 # overwrites the bound output buffer ...
        self.assertTrue(torch.equal(r0.log, log0))                   # ... but not the result nor the stored history of frame 0

    def test_frames_larger_than_the_graph_are_rejected(self):
        big = replace(self.seq.frame(0), noisy=torch.zeros(3, 600, 600), albedo=torch.zeros(3, 600, 600), normal=torch.zeros(3, 600, 600),
                      depth=torch.zeros(1, 600, 600), flow=torch.zeros(2, 600, 600), ref=None, noisy_b=None)
        with self.assertRaisesRegex(ValueError, "larger than"):
            self.engine.denoise(big)

    def test_larger_graph_tiles_the_frame_and_crops_the_result(self):
        path = ROOT / "checkpoints" / "luminart_720p_fp16.onnx"
        if not path.exists():
            self.skipTest("luminart_720p_fp16.onnx not exported")
        big = D.DenoiserEngine(path)
        a = self.engine.denoise(self.seq.frame(0))
        b = big.denoise(self.seq.frame(0))
        self.assertEqual((big.graph_size, tuple(b.linear.shape)), ((720, 1280), (3, 512, 512)))
        ref = self.seq.frame(0).ref.cuda()[None]
        expo = T.exposure_from_reference(ref)
        self.assertGreater(float(T.psnr(T.display(b.linear[None], expo), T.display(a.linear[None], expo))[0]), 30.0)   # only the borders differ
        self.assertTrue(bool(torch.isfinite(b.linear).all()))


class TestViewerPixels(unittest.TestCase):
    def test_wipe_divider_and_rgba(self):
        left, right = torch.zeros(3, 8, 10), torch.ones(3, 8, 10) * 0.5
        img = V.wipe(left, right, 0.5)                                   # split at x = 5, 2 px white divider on columns 4 and 5
        self.assertTrue(bool((img[..., :4] == 0).all()) and bool((img[..., 6:] == 0.5).all()) and bool((img[..., 4:6] == 1).all()))
        self.assertTrue(bool((V.wipe(left, right, 0.0)[..., 1:] == 0.5).all()) and bool((V.wipe(left, right, 1.0)[..., :9] == 0).all()))
        rgba = V.to_rgba8(torch.stack([torch.zeros(4, 6), torch.full((4, 6), 0.5), torch.ones(4, 6)]))
        self.assertEqual((rgba.shape, rgba.dtype), ((4, 6, 4), np.uint8))
        self.assertEqual(rgba[0, 0].tolist(), [0, 128, 255, 255])

    def test_hsv_flow_normal_depth_and_error_views(self):
        torch.testing.assert_close(V.hsv_to_rgb(*(torch.tensor([[v]]) for v in (0.0, 1.0, 1.0))).flatten(), torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(V.hsv_to_rgb(*(torch.tensor([[v]]) for v in (1 / 3, 1.0, 1.0))).flatten(), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6, rtol=0)
        torch.testing.assert_close(V.hsv_to_rgb(*(torch.tensor([[v]]) for v in (2 / 3, 1.0, 1.0))).flatten(), torch.tensor([0.0, 0.0, 1.0]), atol=1e-6, rtol=0)
        flow = torch.zeros(2, 4, 4)
        flow[0, 1, 1] = 8.0                                              # one pixel moving right by 8 px: red; everything else static: black
        rgb = V.flow_to_rgb(flow)
        self.assertEqual(rgb[:, 1, 1].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(float(rgb[:, 0, 0].abs().sum()), 0.0)
        normal = torch.zeros(3, 2, 2)
        normal[2, 0, 0] = 1.0                                            # a camera-facing surface; the other pixels are sky
        nv = V.normal_vis(normal)
        self.assertEqual(nv[:, 0, 0].tolist(), [0.5, 0.5, 1.0])
        self.assertAlmostEqual(float(nv[0, 1, 1]), 0.08, places=5)
        dv = V.depth_vis(torch.rand(1, 5, 7))
        self.assertEqual(tuple(dv.shape), (3, 5, 7))
        self.assertTrue(float(dv.min()) >= 0.0 and float(dv.max()) <= 1.0)
        a = torch.rand(3, 6, 6)
        self.assertEqual(float(V.error_heatmap(a, a).sum(0).max()), float(V.error_heatmap(a, a).sum(0).min()))   # no error: one flat colour

    def test_mirror_tile_equals_numpy_symmetric_padding_in_the_engine_and_the_exporter(self):
        import export_onnx as E
        for fh, fw, h, w in ((512, 512, 720, 1280), (300, 400, 720, 1280), (5, 7, 23, 9), (4, 4, 4, 4)):
            x = torch.randn(1, 2, fh, fw)
            want = torch.from_numpy(np.pad(x.numpy(), ((0, 0), (0, 0), (0, h - fh), (0, w - fw)), mode="symmetric"))
            for tile in (D.mirror_tile, E.mirror_tile):
                self.assertTrue(torch.equal(tile(x, h, w), want), f"{tile.__module__} {fh}x{fw} -> {h}x{w}")

    @unittest.skipUnless(HAVE, NEED)
    def test_renderer_views_metrics_and_the_training_display_transform(self):
        engine = D.DenoiserEngine()
        seq = D.Sequence(SEQ19, with_ref=True).load_all()
        for t in range(8):
            frame, result = seq.frame(t), engine.denoise(seq.frame(t))
        renderer = V.Renderer("cuda")
        ref_gpu = frame.ref.cuda()
        sources = renderer.prepare(result, ref_gpu)
        self.assertEqual(set(sources), set(V.SPLIT_SOURCES) | {"Albedo", "View Normals", "Depth", "Disocclusion Mask", "Motion Vectors"})
        for mode in V.VIEW_MODES:
            img = renderer.compose(sources, mode, "1-SPP Noisy", "LuminaRT Denoised", 0.5)
            self.assertEqual(tuple(img.shape), (3, 512, 512), mode)
            self.assertTrue(bool(torch.isfinite(img).all()) and 0.0 <= float(img.min()) and float(img.max()) <= 1.0, mode)
        ref = frame.ref.cuda()[None]                                     # the viewer shows exactly train.py's display transform
        want = T.display(frame.noisy.cuda()[None], T.exposure_from_reference(ref))[0]
        self.assertTrue(torch.equal(sources["1-SPP Noisy"], want))
        m = renderer.metrics(result, ref_gpu)                            # seq_0019 frame 7, noise seed A: the numbers of the grid captions
        self.assertAlmostEqual(m["noisy"][0], 10.71, delta=0.02)
        self.assertAlmostEqual(m["denoised"][0], 24.00, delta=0.02)
        self.assertGreater(m["denoised"][1], m["noisy"][1] + 0.3)
        self.assertGreater(float(renderer.prepare(result, ref_gpu, ev=1.0)["LuminaRT Denoised"].mean()), float(sources["LuminaRT Denoised"].mean()))
        self.assertIsNone(renderer.metrics(result, None))                # no reference (train sequences): grey placeholders, no metrics
        self.assertEqual(tuple(renderer.prepare(result, None)["Abs Error Heatmap"].shape), (3, 512, 512))


@unittest.skipUnless(HAVE, NEED)
class TestViewerLogic(unittest.TestCase):
    """The playback / history state machine of the app, without any window."""

    def test_playback_seek_replay_and_sequence_switch(self):
        args = argparse.Namespace(onnx=None, dataset_dir=None, split="val", sequence="seq_0019", fps=30.0, paused=True, no_vram_monitor=True,
                                  selftest=False, screenshot=None)
        app = V.ViewerApp(args)
        self.assertEqual(app.seq.name, "seq_0019")                       # the mirror-pillar scene opens first
        app.seq.load_all()
        app.update(time.perf_counter())
        self.assertEqual((app.result.frame_index, app.result.history_reset, app.rgba.shape), (0, "start", (512, 512, 4)))
        app.playing = True                                               # play: each tick feeds the next frame the previous output
        for expect in (1, 2, 3):
            app.last_tick = 0.0
            app.update(time.perf_counter())
            self.assertEqual((app.result.frame_index, app.result.history_used), (expect, True))
        app.goto(6)                                                      # seek: reset + silent replay of frames 0..5, then frame 6 with history
        app.update(time.perf_counter())
        self.assertEqual((app.result.frame_index, app.result.history_used, app.result.history_reset), (6, True, None))
        replayed = app.engine._prev.index
        self.assertEqual(replayed, 6)
        seek6 = app.result.log.clone()                                   # ... and shows exactly what sequential playback produces
        app.engine.reset_history()
        for k in range(7):
            sequential = app.engine.denoise(app.seq.frame(k))
        torch.testing.assert_close(seek6, sequential.log, rtol=0, atol=1e-3)
        app.last_done = None                                             # the engine's history was borrowed: let the app rebuild its own
        app.toggle_temporal(False)                                       # Spatial-Only
        app.update(time.perf_counter())
        self.assertEqual((app.result.history_used, app.result.history_reset), (False, "spatial-only"))
        app.toggle_temporal(True)
        app.goto(7)
        app.update(time.perf_counter())
        self.assertTrue(app.result.history_used)                         # rebuilt from a clean state after the toggle
        app.last_tick = 0.0
        app.update(time.perf_counter())                                  # loop: 7 -> 0 restarts the history
        self.assertEqual((app.result.frame_index, app.result.history_reset), (0, "start"))
        app.select_sequence(0)                                           # another sequence: history restarts
        app.seq.load_all()
        app.update(time.perf_counter())
        self.assertEqual((app.result.frame_index, app.result.history_reset, app.seq.name), (0, "start", app.sequences[0].name))
        app.playing, shown = False, set()
        for mode in range(len(V.VIEW_MODES)):                            # every view mode composes its own frame
            app.view_mode, app.tex_dirty = mode, True
            app.update(time.perf_counter())
            self.assertEqual(app.rgba.shape, (512, 512, 4))
            shown.add(app.rgba.tobytes())
        self.assertEqual(len(shown), len(V.VIEW_MODES))
        app.engine.vram.stop()


def _imgui_available():
    try:
        import imgui_bundle  # noqa: F401
        import moderngl  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(HAVE and _imgui_available(), NEED + " and imgui-bundle / moderngl")
class TestViewerSelfTest(unittest.TestCase):
    def test_scripted_run_of_the_real_gui_in_a_hidden_window(self):
        out = subprocess.run([sys.executable, str(ROOT / "runtime" / "viewer.py"), "--selftest", "--no-vram-monitor"], capture_output=True,
                             text=True, cwd=ROOT, timeout=300)
        self.assertEqual(out.returncode, 0, out.stdout[-1500:] + out.stderr[-1500:])
        self.assertIn("selftest OK", out.stdout)
        self.assertIn("CUDAExecutionProvider", out.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
