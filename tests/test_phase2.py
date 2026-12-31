"""Phase 2 checkpoint tests: model, warping, dataset, view-space normals, augmentation invariance, losses, end-to-end.

Usage (from the project root):  RT\\Scripts\\python.exe tests\\test_phase2.py
Needs the rendered dataset (with camera matrices in meta.json) and a CUDA GPU for the FP16 tests; the tests that read dataset/ are skipped
(with the reason) in a code-only clone that does not have it.
"""
import functools
import sys
import time
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data_gen"))
from dataset import LuminaDataset, remodulate, transform  # noqa: E402
from losses import LuminaLoss, edge_weights, radiance_l1, temporal_loss  # noqa: E402
from model import LuminaRTNet, count_parameters  # noqa: E402
from verify_exr import DEPTH_FAR, load_exr, load_noisy  # noqa: E402
from warping import blender_vector_to_flow, disocclusion_mask, in_bounds, reproject, warp, warp_blender  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
DATASET_DIR = ROOT / CFG["data"]["dataset_dir"]  # an absolute dataset_dir in the config is kept as it is
HAVE_DATASET = all(any((DATASET_DIR / split).glob("seq_*")) for split in ("train", "val"))
NEED_DATASET = "needs the rendered dataset/ (train/ and val/ sequences, see data_gen/generate_dataset.py)"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
F_PX = 512 * 28.0 / 36.0  # Blender: 28 mm lens on a 36 mm sensor fitted to the 512 px side
OPS = [(h, v, r) for h in (False, True) for v in (False, True) for r in range(4)]  # every flip / rotation combination


@functools.lru_cache(maxsize=None)
def val_seq(i):
    return LuminaDataset("val").load(i)


def depth_normals(depth_m):
    """z-depth [H, W] (m) -> camera-facing unit normals [H-2, W-2, 3] in the image frame, from the geometry alone."""
    h, w = depth_m.shape
    u = (np.arange(w) + 0.5 - w / 2)[None, :] / F_PX
    v = (np.arange(h) + 0.5 - h / 2)[:, None] / F_PX
    p = np.stack([depth_m * u, depth_m * v, -depth_m], -1)
    n = np.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1])
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    to_cam = -p[1:-1, 1:-1]
    return n * np.sign((n * to_cam).sum(-1, keepdims=True) + 1e-12), to_cam


def normal_agreement(normal, depth_m):
    """normal [H, W, 3] vs depth-derived normals: (fraction of geometry facing the camera, cosines on flat pixels)."""
    geo = (depth_m < DEPTH_FAR)[1:-1, 1:-1]
    ng, to_cam = depth_normals(np.where(depth_m < DEPTH_FAR, depth_m, DEPTH_FAR))
    ns = normal[1:-1, 1:-1]
    facing = ((ns * to_cam).sum(-1) > 0)[geo].mean()
    flat = geo.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        flat &= (ns * np.roll(np.roll(normal, dy, 0), dx, 1)[1:-1, 1:-1]).sum(-1) > 0.9995
    return float(facing), (ns * ng).sum(-1)[flat]


def expected_param_count(m):
    ch = [round(m["base_channels"] * k) for k in m["channel_multipliers"]]
    conv = lambda i, o: i * o * 9 + o
    enc = sum(conv(a, b) + conv(b, b) for a, b in zip([m["in_channels"]] + ch[:3], ch[:4]))
    bottleneck = conv(ch[3], ch[4]) + conv(ch[4], ch[4])
    dec = sum(conv(ch[i + 1] + ch[i], ch[i]) + conv(ch[i], ch[i]) for i in range(4))
    return enc + bottleneck + dec + conv(ch[0], m["out_channels"])


def model_input(noisy, hist, mask, normal, depth, albedo):
    return torch.cat([noisy, hist, mask, normal, depth, albedo], dim=1)  # 3 + 3 + 1 + 3 + 1 + 3 = 14 channels


def run_sequence(model, noisy, albedo, normal, depth, flow, tbptt=4):
    """Recurrent pass over T frames of one seed. noisy/albedo/normal/depth/flow: [B, T, C, H, W].

    Returns per-frame predictions and, for t >= 1, (warped previous prediction, disocclusion mask).
    At t = 0 the history is the noisy input itself and M = 0 (no real history exists).
    """
    preds, temporal, hist = [], [None], None
    for t in range(noisy.shape[1]):
        if t == 0:
            hist_w, mask = noisy[:, 0], torch.zeros_like(depth[:, 0])
        else:
            if t % tbptt == 0:
                hist = hist.detach()
            hist_w, mask = reproject(hist, depth[:, t], normal[:, t], depth[:, t - 1], normal[:, t - 1], flow[:, t])
            temporal.append((hist_w, mask))
        x = model_input(noisy[:, t], hist_w, mask, normal[:, t], depth[:, t], albedo[:, t])
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            hist = model(x)
        preds.append(hist.float())
    return preds, temporal


# --------------------------------------------------------------------------- #
class TestModel(unittest.TestCase):
    def test_parameter_count_exact(self):
        net = LuminaRTNet.from_config(CFG["model"])
        n = count_parameters(net)
        self.assertEqual(n, expected_param_count(CFG["model"]))
        self.assertEqual(n, 775_523)
        print(f"\n  parameters: {n:,} (blueprint estimate ~1.2M; the specified layers sum to {n:,})")

    def test_untrained_output_is_the_blend(self):
        net = LuminaRTNet.from_config(CFG["model"]).eval()
        x = torch.rand(1, 14, 40, 56)
        with torch.no_grad():
            out = net(x)
        base = x[:, 6:7] * x[:, 3:6] + (1 - x[:, 6:7]) * x[:, 0:3]
        self.assertEqual(float((out - base).abs().max()), 0.0)

    def test_odd_sizes_are_padded_and_cropped(self):
        net = LuminaRTNet.from_config(CFG["model"]).eval()
        for h, w in ((75, 100), (33, 17), (16, 16), (1080, 40)):
            with torch.no_grad():
                self.assertEqual(tuple(net(torch.rand(1, 14, h, w)).shape), (1, 3, h, w))

    def _fwd_bwd(self, b, h, w):
        net = LuminaRTNet.from_config(CFG["model"]).to(DEVICE)
        torch.nn.init.normal_(net.head.weight, std=0.02)  # untrained head is zero; randomise so every layer gets gradient
        x = torch.rand(b, 14, h, w, device=DEVICE)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        loss = out.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        self.assertEqual(tuple(out.shape), (b, 3, h, w))
        self.assertTrue(bool(torch.isfinite(out).all()), "non-finite output under fp16 autocast")
        bad = [n for n, p in net.named_parameters() if p.grad is None or not bool(torch.isfinite(p.grad).all())]
        self.assertEqual(bad, [], "missing / non-finite gradients")
        print(f"\n  fp16 fwd+bwd {b}x14x{h}x{w} -> {tuple(out.shape)}: finite output + grads for all "
              f"{sum(1 for _ in net.parameters())} tensors, {time.time() - t0:.2f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed")
    def test_fp16_forward_backward_512(self):
        self._fwd_bwd(2, 512, 512)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed")
    def test_fp16_forward_backward_1080p(self):
        self._fwd_bwd(1, 1080, 1920)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed")
    def test_fp16_matches_fp32(self):
        net = LuminaRTNet.from_config(CFG["model"]).to(DEVICE).eval()
        torch.nn.init.normal_(net.head.weight, std=0.05)
        x = torch.rand(1, 14, 256, 256, device=DEVICE)
        with torch.no_grad():
            ref = net(x)
            with torch.autocast("cuda", dtype=torch.float16):
                half = net(x).float()
        rel = float((ref - half).abs().max() / ref.abs().max())
        print(f"\n  fp16 vs fp32 max relative difference: {rel:.2e}")
        self.assertLess(rel, 2e-2)


# --------------------------------------------------------------------------- #
class TestWarping(unittest.TestCase):
    def test_identity_and_integer_shifts(self):
        x = torch.rand(1, 3, 40, 56)
        z = torch.zeros(1, 2, 40, 56)
        self.assertLess(float((warp(x, z) - x).abs().max()), 1e-5)
        f = z.clone(); f[:, 0] = 3
        self.assertLess(float((warp(x, f)[..., :-3] - x[..., 3:]).abs().max()), 1e-5)
        f = z.clone(); f[:, 1] = -2
        self.assertLess(float((warp(x, f)[..., 2:, :] - x[..., :-2, :]).abs().max()), 1e-5)
        f = z.clone(); f[:, 0] = 3
        self.assertAlmostEqual(float(in_bounds(f).mean()), 53 / 56, places=5)

    def test_blender_vector_rule(self):
        """Sampling at (x + prev_dx, y - prev_dy): +prev_dx moves right, +prev_dy (bottom-up) moves UP the image."""
        x = torch.rand(1, 3, 40, 56)
        v = torch.zeros(1, 4, 40, 56); v[:, 0] = 2; v[:, 1] = 3
        out = warp_blender(x, v)
        self.assertLess(float((out[..., 3:, :-2] - x[..., :-3, 2:]).abs().max()), 1e-5)  # out[y, x] = x[y - 3, x + 2]
        self.assertTrue(torch.equal(out, warp(x, blender_vector_to_flow(v))))

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_real_frames_beat_no_warp(self):
        s = val_seq(0)
        ratios = []
        for t in range(1, 8):
            geo = (s["depth"][t, 0] < 1.0)
            m = torch.zeros_like(geo); m[8:-8, 8:-8] = True; m &= geo
            warped = warp(s["albedo"][t - 1:t], s["flow"][t:t + 1])[0]
            e_w = float((warped - s["albedo"][t]).abs().mean(0)[m].mean())
            e_0 = float((s["albedo"][t - 1] - s["albedo"][t]).abs().mean(0)[m].mean())
            ratios.append(e_w / e_0)
        print(f"\n  warp error / no-warp error over 7 pairs: median {np.median(ratios):.3f}, max {max(ratios):.3f}")
        self.assertLess(np.median(ratios), 0.3)
        self.assertLess(max(ratios), 0.5)

    @unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
    def test_mask_is_high_on_static_geometry_and_low_on_a_disocclusion(self):
        for i in (0, 12):
            s = val_seq(i)
            for t in range(1, 8):
                m = disocclusion_mask(s["depth"][t:t + 1], s["normal"][t:t + 1], s["depth"][t - 1:t],
                                      s["normal"][t - 1:t], s["flow"][t:t + 1])
                geo = s["depth"][t:t + 1] < 1.0
                self.assertGreater(float(m[geo].median()), 0.75, f"val {i} t={t}")
                self.assertLess(float((m[geo] < 0.5).float().mean()), 0.25, f"val {i} t={t}")
                self.assertTrue(bool((m >= 0).all() and (m <= 1).all()))
        # synthetic: a near square slides 6 px right over a far wall; the strip it uncovers must be rejected
        h = w = 64
        depth_p = torch.full((1, 1, h, w), 0.5); depth_p[..., 20:44, 10:30] = 0.1
        depth_c = torch.full((1, 1, h, w), 0.5); depth_c[..., 20:44, 16:36] = 0.1
        n = torch.zeros(1, 3, h, w); n[:, 2] = 1.0
        flow = torch.zeros(1, 2, h, w); flow[:, 0, 20:44, 16:36] = -6.0  # the square's pixels came from 6 px to the left
        m = disocclusion_mask(depth_c, n, depth_p, n, flow)
        self.assertLess(float(m[..., 30, 10:16].max()), 0.01)    # wall uncovered by the square: history is stale
        self.assertGreater(float(m[..., 30, 16:36].min()), 0.99)  # the square itself is tracked correctly
        self.assertGreater(float(m[..., 30, 40:60].min()), 0.99)  # untouched wall keeps its history


# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestDataset(unittest.TestCase):
    def test_item_shapes_and_values(self):
        s = val_seq(0)
        shapes = {"noisy_a": (8, 3, 512, 512), "noisy_b": (8, 3, 512, 512), "albedo": (8, 3, 512, 512),
                  "guard": (8, 3, 512, 512), "normal": (8, 3, 512, 512), "depth": (8, 1, 512, 512),
                  "flow": (8, 2, 512, 512), "ref": (3, 512, 512)}
        for k, shp in shapes.items():
            self.assertEqual(tuple(s[k].shape), shp, k)
            self.assertEqual(s[k].dtype, torch.float32, k)
            self.assertTrue(bool(torch.isfinite(s[k]).all()), k)
        self.assertGreaterEqual(float(s["depth"].min()), 0.0)
        self.assertEqual(float(s["depth"].max()), 1.0)  # sky (1e10 m) clamped to DEPTH_FAR / DEPTH_FAR
        sky = s["depth"] >= 1.0
        self.assertTrue(bool((s["normal"].norm(dim=1, keepdim=True)[sky] == 0).all()), "sky normals must be 0")
        geo_len = s["normal"].norm(dim=1, keepdim=True)[~sky]
        self.assertLess(float((geo_len - 1).abs().max()), 1e-4, "view-space normals must stay unit length")

    def test_train_item_is_cropped_augmented_and_has_no_ref(self):
        torch.manual_seed(3)
        it = LuminaDataset("train")[0]
        self.assertEqual(tuple(it["noisy_a"].shape), (8, 3, 256, 256))
        self.assertEqual(tuple(it["flow"].shape), (8, 2, 256, 256))
        self.assertNotIn("ref", it)
        self.assertTrue(all(bool(torch.isfinite(v).all()) for v in it.values() if torch.is_tensor(v)))

    def test_training_items_draw_every_flip_rotation_and_varied_crops(self):
        """The augmentation must really be random: all 16 flip / rotation combinations and crops anywhere in the frame;
        validation items are never augmented or cropped."""
        import dataset as D
        seen = []
        record = lambda sample, top=0, left=0, size=None, hflip=False, vflip=False, rot=0: seen.append((top, left, size, hflip, vflip, rot % 4))
        for split in ("train", "val"):
            ds = LuminaDataset(split)
            ds.load = lambda i: {"depth": torch.zeros(8, 1, 512, 512)}   # only the frame size matters here, no EXR decoding
            with unittest.mock.patch.object(D, "transform", side_effect=record):
                torch.manual_seed(0)
                for _ in range(200):
                    ds[0]
        train, val = seen[:200], seen[200:]
        self.assertEqual({(h, v, r) for _, _, _, h, v, r in train}, set(OPS))
        self.assertEqual({size for _, _, size, *_ in train}, {256})
        tops, lefts = [t for t, *_ in train], [l for _, l, *_ in train]
        self.assertTrue(0 <= min(tops) < 32 and 224 < max(tops) <= 256 and 0 <= min(lefts) < 32 and 224 < max(lefts) <= 256)
        self.assertEqual(set(val), {(0, 0, None, False, False, 0)})

    def test_fast_radiance_reader_is_bit_identical_to_the_full_loader(self):
        """load_noisy (Combined part only: seed B and the references) must return exactly load_exr's radiance."""
        d = LuminaDataset("val").dirs[4]
        for name in ("frame_0000_seedA.exr", "frame_0003_seedB.exr", "frame_0006_ref.exr"):
            fast, full = load_noisy(d / name), load_exr(d / name)["noisy"]
            self.assertEqual((fast.dtype, fast.shape), (full.dtype, full.shape))
            self.assertTrue(np.array_equal(fast, full), name)

    def test_albedo_guard_and_remodulation_roundtrip(self):
        s, eps = val_seq(0), CFG["data"]["epsilon"]
        d = LuminaDataset("val").dirs[0]
        for t in (0, 5):
            a = load_exr(d / f"frame_{t:04d}_seedA.exr")
            albedo = torch.from_numpy(a["albedo"]).permute(2, 0, 1)
            noisy = torch.from_numpy(a["noisy"]).permute(2, 0, 1)
            self.assertTrue(torch.equal(s["guard"][t] > 0.5, albedo < 1e-2), "guard mask != (albedo < 1e-2)")
            self.assertTrue(bool((s["guard"][t] > 0.5).any()), "expected sky pixels under the guard")
            back = remodulate(s["noisy_a"][t], s["albedo"][t], s["guard"][t], eps)
            rel = float(((back - noisy).abs() / noisy.abs().clamp(min=1e-3)).max())
            self.assertLess(rel, 1e-4, f"remodulate(log_demod(C)) != C at t={t}")
            self.assertLess(float(s["noisy_a"][t].max()), 8.0, "demodulation blew up")

    def test_normals_are_true_view_space(self):
        """+X right, +Y down, +Z towards the camera, verified against normals rebuilt from the depth map alone."""
        for i in (0, 6, 12):
            s = val_seq(i)
            for t in (0, 4):
                facing, cos = normal_agreement(s["normal"][t].permute(1, 2, 0).numpy(), s["depth"][t, 0].numpy() * DEPTH_FAR)
                self.assertGreater(facing, 0.999, f"val {i} t={t}: normals do not face the camera")
                self.assertGreater(float(np.median(cos)), 0.999, f"val {i} t={t}: normals disagree with depth geometry")
                n = s["normal"][t].numpy()
                floor, ceil = n[:, -12:, 192:320].reshape(3, -1).mean(1), n[:, :12, 192:320].reshape(3, -1).mean(1)
                self.assertLess(floor[1], -0.9, "floor normal must point UP (-Y, since +Y is down)")
                self.assertGreater(ceil[1], 0.9, "ceiling normal must point DOWN (+Y)")
                geo = s["depth"][t, 0].numpy() < 1.0
                self.assertGreater(float(n[2][geo].mean()), 0.2, "+Z must point towards the camera on average")
                centre, has_geo = n[2, 224:288, 224:288], geo[224:288, 224:288]
                if has_geo.sum() > 100:  # surfaces seen head-on: n_z ~ +1 (oblique ones at the frame edge may dip below 0)
                    self.assertGreater(float(np.median(centre[has_geo])), 0.8, "head-on surfaces must have n_z ~ +1")


# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestAugmentation(unittest.TestCase):
    def test_flow_rules_are_exact_for_every_flip_and_rotation(self):
        """warp(T(prev), T(flow)) must equal T(warp(prev, flow)) - any wrong vector sign shows up immediately."""
        for i in (0, 6):
            s = val_seq(i)
            for (h, v, r) in OPS:
                aug = transform({"albedo": s["albedo"], "flow": s["flow"]}, hflip=h, vflip=v, rot=r)
                for t in (1, 4, 7):
                    lhs = warp(aug["albedo"][t - 1:t], aug["flow"][t:t + 1])
                    rhs = transform({"albedo": warp(s["albedo"][t - 1:t], s["flow"][t:t + 1])}, hflip=h, vflip=v, rot=r)["albedo"]
                    self.assertLess(float((lhs - rhs).abs().max()), 1e-4, f"val {i} t={t} hflip={h} vflip={v} rot={r}")

    def test_augmented_warp_still_matches_the_augmented_frame(self):
        s = val_seq(0)
        for (h, v, r) in OPS:
            aug = transform({"albedo": s["albedo"], "flow": s["flow"], "depth": s["depth"]}, hflip=h, vflip=v, rot=r)
            errs = []
            for t in range(1, 8):
                geo = aug["depth"][t, 0] < 1.0
                m = torch.zeros_like(geo); m[8:-8, 8:-8] = True; m &= geo
                warped = warp(aug["albedo"][t - 1:t], aug["flow"][t:t + 1])[0]
                errs.append(float((warped - aug["albedo"][t]).abs().mean(0)[m].mean()) / float((aug["albedo"][t - 1] - aug["albedo"][t]).abs().mean(0)[m].mean()))
            self.assertLess(np.median(errs), 0.3, f"hflip={h} vflip={v} rot={r}: warped t-1 no longer matches t")

    def test_normal_rules_agree_with_the_geometry_for_every_flip_and_rotation(self):
        """Transformed normals must still match normals rebuilt from the transformed depth (view-space invariance)."""
        for i in (0, 6):
            s = val_seq(i)
            for (h, v, r) in OPS:
                aug = transform({"normal": s["normal"][3:4], "depth": s["depth"][3:4]}, hflip=h, vflip=v, rot=r)
                facing, cos = normal_agreement(aug["normal"][0].permute(1, 2, 0).numpy(), aug["depth"][0, 0].numpy() * DEPTH_FAR)
                self.assertGreater(facing, 0.999, f"val {i} hflip={h} vflip={v} rot={r}")
                self.assertGreater(float(np.median(cos)), 0.999, f"val {i} hflip={h} vflip={v} rot={r}")

    def test_mask_is_equivariant(self):
        s = val_seq(0)
        keys = {"depth": s["depth"], "normal": s["normal"], "flow": s["flow"]}
        base = disocclusion_mask(s["depth"][4:5], s["normal"][4:5], s["depth"][3:4], s["normal"][3:4], s["flow"][4:5])
        for (h, v, r) in OPS:
            aug = transform(keys, hflip=h, vflip=v, rot=r)
            m = disocclusion_mask(aug["depth"][4:5], aug["normal"][4:5], aug["depth"][3:4], aug["normal"][3:4], aug["flow"][4:5])
            ref = transform({"depth": base}, hflip=h, vflip=v, rot=r)["depth"]
            self.assertLess(float((m - ref).abs().max()), 1e-3, f"hflip={h} vflip={v} rot={r}")

    def test_crop_is_synchronized_across_frames_and_maps(self):
        s = val_seq(0)
        c = transform(s, top=37, left=101, size=256, hflip=True, rot=1)
        self.assertEqual(tuple(c["noisy_a"].shape), (8, 3, 256, 256))
        self.assertEqual(tuple(c["ref"].shape), (3, 256, 256))
        ref = transform({"albedo": s["albedo"][:, :, 37:293, 101:357]}, hflip=True, rot=1)["albedo"]
        self.assertTrue(torch.equal(c["albedo"], ref))


# --------------------------------------------------------------------------- #
class TestLosses(unittest.TestCase):
    def test_basic_properties(self):
        crit = LuminaLoss.from_config(CFG["training"])
        self.assertEqual(crit.weights, {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5})
        a, b = torch.rand(2, 3, 24, 24, requires_grad=True), torch.rand(2, 3, 24, 24, requires_grad=True)
        na, nb = torch.rand(2, 3, 24, 24), torch.rand(2, 3, 24, 24)
        nrm, dep = torch.zeros(2, 3, 24, 24), torch.rand(2, 1, 24, 24)
        nrm[:, 2] = 1.0
        out = crit(a, b, na, nb, nrm, dep, temporal=(torch.rand(2, 3, 24, 24), torch.rand(2, 3, 24, 24), torch.rand(2, 1, 24, 24)))
        swapped = crit(b, a, nb, na, nrm, dep, temporal=None)
        self.assertTrue(all(bool(torch.isfinite(v)) for v in out.values()))
        out["total"].backward()
        self.assertTrue(bool(torch.isfinite(a.grad).all()) and bool(a.grad.abs().sum() > 0))
        self.assertEqual(float(crit(a.detach(), b.detach(), na, nb, nrm, dep)["total"]), float(swapped["total"]))
        self.assertEqual(float(radiance_l1(na, na)), 0.0)
        self.assertEqual(float(temporal_loss(a, a, torch.ones(2, 1, 24, 24))), 0.0)

    def test_edge_weights_close_at_silhouettes(self):
        nrm = torch.zeros(1, 3, 8, 16); nrm[:, 2] = 1.0
        nrm[:, 2, :, 8:], nrm[:, 0, :, 8:] = 0.0, 1.0          # 90 degree crease between column 7 and 8
        dep = torch.full((1, 1, 8, 16), 0.3)
        wx, _ = edge_weights(nrm, dep)
        self.assertLess(float(wx[..., 7].max()), 0.01)
        self.assertGreater(float(wx[..., :7].min()), 0.99)


# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAVE_DATASET, NEED_DATASET)
class TestEndToEnd(unittest.TestCase):
    def _batch(self, size=128):
        torch.manual_seed(0)
        s = transform(LuminaDataset("val").load(0), top=100, left=140, size=size)
        keys = ("noisy_a", "noisy_b", "albedo", "normal", "depth", "flow")
        return {k: s[k][None].to(DEVICE) for k in keys}

    def _loss(self, net, crit, b):
        pa, ta = run_sequence(net, b["noisy_a"], b["albedo"], b["normal"], b["depth"], b["flow"])
        pb, tb = run_sequence(net, b["noisy_b"], b["albedo"], b["normal"], b["depth"], b["flow"])
        total, parts = 0.0, None
        for t in range(len(pa)):
            temp = None if t == 0 else (ta[t][0], tb[t][0], ta[t][1])
            out = crit(pa[t], pb[t], b["noisy_a"][:, t], b["noisy_b"][:, t], b["normal"][:, t], b["depth"][:, t], temporal=temp)
            total = total + out["total"] / len(pa)
            parts = out
        return total, parts

    def test_recurrent_pass_all_8_frames_fp16_finite_and_differentiable(self):
        net = LuminaRTNet.from_config(CFG["model"]).to(DEVICE)
        crit = LuminaLoss.from_config(CFG["training"])
        total, parts = self._loss(net, crit, self._batch())
        total.backward()
        self.assertTrue(bool(torch.isfinite(total)))
        bad = [n for n, p in net.named_parameters() if p.grad is None or not bool(torch.isfinite(p.grad).all())]
        self.assertEqual(bad, [])
        print(f"\n  8-frame A/B recurrent pass, loss {float(total):.4f} (last frame: " +
              ", ".join(f"{k} {float(v):.4f}" for k, v in parts.items()) + ")")

    def test_smoke_loss_goes_down(self):
        """80 optimiser steps on one crop: confirms gradients reach the model (this is not training)."""
        torch.manual_seed(1)
        net = LuminaRTNet.from_config(CFG["model"]).to(DEVICE)
        crit = LuminaLoss.from_config(CFG["training"])
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        b = self._batch(96)
        losses = []
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            total, _ = self._loss(net, crit, b)
            total.backward()
            opt.step()
            losses.append(float(total))
        first, last = float(np.mean(losses[:3])), float(np.mean(losses[-5:]))
        print(f"\n  smoke: loss {first:.4f} -> {last:.4f} over 80 steps ({(1 - last / first) * 100:.1f}% lower)")
        self.assertLess(last, 0.95 * first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
