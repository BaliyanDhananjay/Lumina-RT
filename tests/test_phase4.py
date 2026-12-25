"""Phase 4 tests: static ONNX export, FP16 conversion, ONNX Runtime CUDA parity, the loud CUDA-provider guard.

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_phase4.py
Needs a CUDA GPU and the pinned onnxruntime-gpu 1.26.0. torch is imported before onnxruntime, as it must be on Windows.
The full pipeline (export of best_v2.pt, parity, validation PSNR / SSIM, latency):  RT\\Scripts\\python.exe src\\export_onnx.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch  # must precede onnxruntime
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data_gen"))
import export_onnx as E  # noqa: E402
from model import LuminaRTNet  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
CUDA = torch.cuda.is_available()
HW = (72, 104)  # neither a multiple of 16: 72 -> 80 and 104 -> 112 exercise the internal reflect pad and the crop


@unittest.skipUnless(CUDA, "CUDA needed")
class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # a true FP32 reference
        torch.manual_seed(0)
        cls.model = LuminaRTNet.from_config(CFG["model"]).cuda().eval()
        torch.nn.init.normal_(cls.model.head.weight, std=0.02)                              # a zero head would make every output = base
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.p32, cls.p16 = d / "t_fp32.onnx", d / "t_fp16.onnx"
        cls.proto32 = E.export_fp32(cls.model, *HW, cls.p32, {"luminart.test": "1"})
        cls.proto16 = E.to_fp16(cls.proto32, cls.p16, {"luminart.test": "1"})
        cls.x = torch.randn(1, 14, *HW, device="cuda")
        with torch.no_grad():
            cls.ref = cls.model(cls.x)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = cls.tf32

    def test_static_export_wrapper_is_exactly_the_model(self):
        with torch.no_grad():
            for h, w in (HW, (64, 96), (33, 47)):                         # padded, already divisible, tiny and odd
                x = torch.randn(1, 14, h, w, device="cuda")
                torch.testing.assert_close(E.StaticExport(self.model, h, w)(x), self.model(x), rtol=0, atol=1e-6)

    def test_graph_contract(self):
        import onnx
        for path in (self.p32, self.p16):
            proto = onnx.load(str(path))
            onnx.checker.check_model(proto, full_check=True)
            self.assertEqual([i.name for i in proto.graph.input], ["features"])
            self.assertEqual([o.name for o in proto.graph.output], ["denoised_log"])
            E.assert_static(proto, *HW)                                   # [1, 14, 72, 104] -> [1, 3, 72, 104], every dim declared
            self.assertEqual(max(op.version for op in proto.opset_import if op.domain in ("", "ai.onnx")), E.OPSET)
            ops = E.describe_graph(proto)[0]
            self.assertIn("Pad", ops)                                     # the internal pad to a multiple of 16 ...
            for dynamic in ("Shape", "Gather", "Mod"):                    # ... with constant amounts: no runtime shape arithmetic
                self.assertNotIn(dynamic, ops)
            self.assertEqual((ops["Conv"], ops["LeakyRelu"], ops["AveragePool"], ops["Resize"]), (19, 18, 4, 4))
        meta = {p.key: p.value for p in onnx.load(str(self.p16)).metadata_props}
        self.assertEqual(meta["luminart.test"], "1")                       # the metadata given to to_fp16 is what ends up in the file
        self.assertEqual(meta["luminart.precision"], "fp16")

    def test_fp16_graph_is_native_fp16_and_topologically_sorted(self):
        import onnx
        ops, dtypes, io = E.describe_graph(self.proto16)
        self.assertEqual(set(dtypes), {"FLOAT16"})                         # every weight / bias (identical zero biases are deduplicated)
        self.assertEqual([t for _, t, _ in io], ["FLOAT16", "FLOAT16"])   # fp16 input and output: no boundary Casts
        scales = {n.input[2] for n in self.proto16.graph.node if n.op_type == "Resize"}
        for n in self.proto16.graph.node:
            if n.op_type == "Cast":
                to = next(a.i for a in n.attribute if a.name == "to")
                if n.output[0] in scales:                                     # the only fp32 left: Resize's `scales` constants (spec: fp32)
                    self.assertEqual(to, onnx.TensorProto.FLOAT)
                else:                                                         # anything else is integer pad bookkeeping, not float compute
                    self.assertNotIn(to, (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16))
        shuffled = onnx.ModelProto()
        shuffled.CopyFrom(self.proto16)
        nodes = list(reversed(shuffled.graph.node))
        del shuffled.graph.node[:]
        shuffled.graph.node.extend(nodes)
        with self.assertRaises(onnx.checker.ValidationError):             # what the converter's output looked like before the sort
            onnx.checker.check_model(shuffled, full_check=True)
        E.topo_sort(shuffled.graph)
        onnx.checker.check_model(shuffled, full_check=True)

    def test_ort_cuda_matches_pytorch_in_fp32_and_fp16(self):
        for path, max_abs, mean_abs in ((self.p32, 1e-4, 1e-5), (self.p16, 3e-2, 2e-3)):
            sess = E.make_session(path)
            self.assertEqual(E.require_cuda(sess)[0], "CUDAExecutionProvider")
            y = E.Bound(sess, *HW).infer(self.x)
            self.assertEqual(tuple(y.shape), (1, 3, *HW))
            self.assertTrue(bool(torch.isfinite(y).all()))
            err = (y - self.ref).abs()
            self.assertLess(float(err.max()), max_abs, path.name)
            self.assertLess(float(err.mean()), mean_abs, path.name)

    def test_validation_adapter_runs_batches_sample_by_sample(self):
        net = E.OrtNet(E.Bound(E.make_session(self.p32), *HW))
        x = torch.randn(3, 14, *HW, device="cuda")
        with torch.no_grad():
            torch.testing.assert_close(net.eval()(x), self.model(x), rtol=0, atol=1e-4)

    def test_cuda_provider_guard_fails_loudly(self):
        import onnxruntime as ort
        cpu = ort.InferenceSession(str(self.p32), providers=["CPUExecutionProvider"])
        with self.assertRaisesRegex(RuntimeError, "NOT active"):
            E.require_cuda(cpu)

    def test_1080p_graph_is_static_with_a_constant_pad(self):
        import onnx
        path = Path(self.tmp.name) / "t_1080.onnx"
        proto = E.export_fp32(self.model, 1080, 1920, path, {})            # pad 1080 -> 1088 inside, crop back
        E.assert_static(onnx.load(str(path)), 1080, 1920)
        ops = E.describe_graph(proto)[0]
        self.assertIn("Pad", ops)
        for dynamic in ("Shape", "Gather", "Mod"):
            self.assertNotIn(dynamic, ops)

    def test_mirror_tile_and_flop_count(self):
        x = torch.randn(1, 3, 512, 512, device="cuda")
        t = E.mirror_tile(x, 720, 1280)
        self.assertEqual(tuple(t.shape), (1, 3, 720, 1280))
        self.assertTrue(torch.equal(t[..., :512, :512], x))
        self.assertTrue(torch.equal(t[..., :512, 512:1024], x.flip(-1)))
        self.assertTrue(torch.equal(t[..., 512:720, :512], x.flip(-2)[..., :208, :]))
        self.assertAlmostEqual(E.conv_gflops(self.model, 720, 1280), 163.9, delta=0.5)


@unittest.skipUnless(CUDA and (ROOT / "checkpoints" / "best_v2.pt").exists(), "needs CUDA and checkpoints/best_v2.pt")
class TestRealCheckpoint(unittest.TestCase):
    def test_best_v2_exports_and_runs_on_cuda(self):
        model, state = E.load_model(ROOT / "checkpoints" / "best_v2.pt", torch.device("cuda"))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 775523)
        h, w = 64, 80
        with tempfile.TemporaryDirectory() as tmp:
            p32 = Path(tmp) / "a32.onnx"
            proto32 = E.export_fp32(model, h, w, p32, E.contract_meta(state, ROOT / "checkpoints" / "best_v2.pt", CFG["data"]["epsilon"]))
            p16 = Path(tmp) / "a16.onnx"
            E.to_fp16(proto32, p16, {})
            x = torch.randn(1, 14, h, w, device="cuda")
            with torch.no_grad():
                ref = model(x)
            y = E.Bound(E.make_session(p16), h, w).infer(x)
            self.assertLess(float((y - ref).abs().max()), 5e-2)
            self.assertTrue(bool(torch.isfinite(y).all()))


class TestLockedCheckpoint(unittest.TestCase):
    """finetune.v2_locked records how best_v2.pt was really trained; the older profiles stay as they were."""

    LOCKED_WEIGHTS = {"radiance_rel_l2": 1.0, "radiance_l1": 0.05, "edge_gradient": 0.0, "edge_smooth": 0.05, "temporal": 0.5}

    def test_v2_locked_is_v2_plus_exactly_the_two_overrides(self):
        v2, locked = CFG["finetune"]["v2"], CFG["finetune"]["v2_locked"]
        self.assertEqual(v2["loss_weights"], {"radiance_rel_l2": 1.0, "radiance_l1": 0.05, "edge_gradient": 0.25, "edge_smooth": 0.05, "temporal": 0.75})
        self.assertEqual(locked["loss_weights"], self.LOCKED_WEIGHTS)
        self.assertEqual({k: v for k, v in v2.items() if k != "loss_weights"}, {k: v for k, v in locked.items() if k != "loss_weights"})
        self.assertEqual(sorted(k for k in v2["loss_weights"] if v2["loss_weights"][k] != locked["loss_weights"][k]), ["edge_gradient", "temporal"])
        unbiased = CFG["finetune"]["unbiased"]                                   # the older profiles are untouched
        self.assertEqual((unbiased["epochs"], unbiased["learning_rate"], unbiased["rel_l2_eps"]), (15, 1e-4, 0.01))
        self.assertEqual(CFG["training"]["loss_weights"], {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5})

    def test_profile_resolves_like_the_original_command_line(self):
        T = E.T
        locked, cfg_locked = T.parse_args(["--tag", "v2_locked"])
        orig, cfg_orig = T.parse_args(["--profile", "v2", "--tag", "v2", "--loss-weight", "edge_gradient=0.0", "--loss-weight", "temporal=0.5"])
        for key in ("epochs", "lr", "batch_size", "workers", "accum_steps", "finetune_from", "weight_decay", "tbptt"):
            self.assertEqual(getattr(locked, key), getattr(orig, key), key)
        self.assertEqual(cfg_locked["training"], {**cfg_orig["training"]})

    @unittest.skipUnless((ROOT / "checkpoints" / "best_v2.pt").exists(), "needs checkpoints/best_v2.pt")
    def test_best_v2_records_the_locked_settings(self):
        s = torch.load(ROOT / "checkpoints" / "best_v2.pt", map_location="cpu", weights_only=True)
        locked = CFG["finetune"]["v2_locked"]
        self.assertEqual(s["epoch"], 17)
        self.assertEqual(s["loss_weights"], self.LOCKED_WEIGHTS)
        self.assertEqual(s["loss_cfg"], {"target_clamp": 100.0, "rel_l2_eps": 0.25, "smooth_sigma": 0.1})
        a = s["args"]
        self.assertEqual((a["epochs"], a["lr"], a["accum_steps"], a["batch_size"], a["finetune_from"]),
                         (locked["epochs"], locked["learning_rate"], locked["accum_steps"], locked["batch_size"], "checkpoints/best_unbiased.pt"))
        self.assertEqual(a["loss_weight"], ["edge_gradient=0.0", "temporal=0.5"])

    @unittest.skipUnless((ROOT / "checkpoints" / "best_v2.pt").exists(), "needs checkpoints/best_v2.pt")
    def test_train_tag_v2_locked_reproduces_every_stored_setting(self):
        """`train.py --tag v2_locked` must resolve to every setting best_v2.pt was trained with (not just the loss weights), so that a
        later edit of configs/default.yaml cannot silently change the reproduction command."""
        s = torch.load(ROOT / "checkpoints" / "best_v2.pt", map_location="cpu", weights_only=True)
        args, cfg = E.T.parse_args(["--tag", "v2_locked"])
        naming = {"tag", "profile", "loss_weight", "config", "ckpt_dir", "log_dir", "resume", "overwrite", "stop_after", "limit_train",
                  "limit_val", "workers"}                                     # run names, paths, debug switches: not part of the recipe
        mine = vars(args)
        for key, value in s["args"].items():
            if key not in naming:
                self.assertEqual(mine.get(key, "<missing>"), value, key)
        crit = E.T.LuminaLoss.from_config(cfg["training"])
        self.assertEqual(crit.weights, s["loss_weights"])
        self.assertEqual({"target_clamp": crit.target_clamp, "rel_l2_eps": crit.rel_l2_eps, "smooth_sigma": crit.smooth_sigma}, s["loss_cfg"])
        self.assertEqual(cfg["model"], s["model_cfg"])
        self.assertEqual(cfg["data"]["epsilon"], s["args"]["eps"])


class TestViewerSizeGraph(unittest.TestCase):
    def test_naming_and_size_selection(self):
        self.assertEqual((E.tag_for(512, 512), E.tag_for(720, 1280), E.tag_for(1080, 1920)), ("512", "720p", "1080p"))
        self.assertEqual(E.tagged("checkpoints/luminart_fp16.onnx", "512").name, "luminart_512_fp16.onnx")
        self.assertEqual(E.tagged("checkpoints/luminart_fp32.onnx", "720p").name, "luminart_720p_fp32.onnx")
        self.assertEqual(E.select_sizes(CFG), [(720, 1280), (1080, 1920), (512, 512)])      # the two delivered sizes stay first and unchanged
        self.assertEqual(E.select_sizes(CFG, "512"), [(512, 512)])
        self.assertEqual(E.select_sizes(CFG, "1080p, 720p"), [(1080, 1920), (720, 1280)])
        with self.assertRaises(SystemExit):
            E.select_sizes(CFG, "4k")

    @unittest.skipUnless(CUDA and (ROOT / "checkpoints" / "luminart_512_fp16.onnx").exists() and (ROOT / "checkpoints" / "best_v2.pt").exists(),
                         "needs CUDA, checkpoints/best_v2.pt and checkpoints/luminart_512_fp16.onnx (run src/export_onnx.py --only 512)")
    def test_exported_512_graphs_on_disk(self):
        import onnx
        for name, dtype in (("luminart_512_fp16.onnx", "FLOAT16"), ("luminart_512_fp32.onnx", "FLOAT")):
            path = ROOT / "checkpoints" / name
            onnx.checker.check_model(str(path), full_check=True)                                # from the file on disk
            proto = onnx.load(str(path))
            E.assert_static(proto, 512, 512)
            ops, dtypes, io = E.describe_graph(proto)
            self.assertEqual(set(dtypes), {dtype})
            self.assertEqual([(n, t) for n, t, _ in io], [("features", dtype), ("denoised_log", dtype)])
            self.assertNotIn("Pad", ops)                                                         # 512 is a multiple of 16: no padding at all
            meta = {p.key: p.value for p in proto.metadata_props}
            self.assertIn("best_v2.pt epoch 17", meta["luminart.checkpoint"])
            self.assertEqual(meta["luminart.val_full_psnr_ssim"], "26.96 dB / 0.644")
        model, _ = E.load_model(ROOT / "checkpoints" / "best_v2.pt", torch.device("cuda"))
        feats = E.real_features(model, CFG)
        with torch.no_grad():
            ref = model(feats["x"])
        y = E.Bound(E.make_session(ROOT / "checkpoints" / "luminart_512_fp16.onnx"), 512, 512).infer(feats["x"])
        self.assertTrue(bool(torch.isfinite(y).all()))
        self.assertLess(float((y - ref).abs().max()), 2e-2)
        self.assertLess(float((y - ref).abs().mean()), 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
