"""LuminaRT Noise2Noise losses (blueprint Phase 2).

All radiance tensors are log-demodulated, log(1 + max(C / (albedo + eps), 0)), shape [B, C, H, W].  The recurrent
model runs once on the seedA sequence (pred_a) and once on seedB (pred_b); each prediction is supervised by the
OTHER seed's noisy frame, whose Monte Carlo noise is independent of the model input.

    radiance_l1    mean |pred - noisy_other_seed|, symmetrised over the two seeds
    edge_gradient  mismatch of the finite differences (dx, dy), weighted by normal/depth smoothness: ~1 on smooth
                   surfaces (shadow boundaries stay sharp), ~0 across silhouettes / creases
    temporal       mean |mask * (pred - prev_warped)|, flicker penalty against the motion-vector-warped history
    radiance_rel_l2  OPTIONAL (off unless `loss_weights` lists it): the Noise2Noise HDR loss on the re-modulated LINEAR radiance
                   C = expm1(I) * (A + eps), (C_pred - C_other_seed)^2 / (stopgrad(C_pred)^2 + rel_l2_eps), with the target
                   clamped at `target_clamp`. L1 in log space converges to the MEDIAN of skewed 1-SPP samples, so renders come
                   out too dark; this term converges to their MEAN, which is what the 512-SPP reference is. A larger
                   rel_l2_eps only flattens the per-pixel weights (still unbiased) and damps dark-pixel firefly gradients.
    edge_smooth    OPTIONAL (off unless listed): edge-aware, edge-preserving total variation of the PREDICTION alone, a
                   bilateral-style smoothness prior against flat-region mottling. Unlike `edge_gradient` it never looks at the
                   noisy target (see edge_aware_smoothness_loss).

Every loss is computed in float32 (inputs are cast), so FP16 autocast training cannot overflow.

Usage:
    criterion = LuminaLoss.from_config(cfg["training"])
    out = criterion(pred_a, pred_b, noisy_a, noisy_b, normal, depth, temporal=(prev_a, prev_b, mask))
    out["total"].backward()
    # with radiance_rel_l2 enabled the albedo / guard mask / demodulation epsilon are needed to go back to linear radiance:
    out = criterion(..., remod=(albedo, guard, eps))
"""
import torch
import torch.nn as nn

from dataset import remodulate

DEFAULT_WEIGHTS = {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5}   # configs/default.yaml training.loss_weights
OPTIONAL_WEIGHTS = ("radiance_rel_l2", "edge_smooth")   # only part of `LuminaLoss.weights` when the config lists them (weight 0 = off)



def _dx(x):
    return x[..., 1:] - x[..., :-1]


def _dy(x):
    return x[..., 1:, :] - x[..., :-1, :]


# --------------------------------------------------------------------------- #
# individual terms
# --------------------------------------------------------------------------- #
def radiance_l1(pred, target):
    return (pred.float() - target.float()).abs().mean()


def symmetric_n2n_l1(pred_a, pred_b, noisy_a, noisy_b):
    """Cross-seed pairing: the seedA prediction against the seedB frame and vice versa."""
    return 0.5 * (radiance_l1(pred_a, noisy_b) + radiance_l1(pred_b, noisy_a))


@torch.no_grad()
def edge_weights(normal, depth, k_n=4.0, k_d=10.0, eps=1e-3):
    """Per adjacent-pixel-pair weights exp(-k_n * dn - k_d * dd) -> (w_x [B,1,H,W-1], w_y [B,1,H-1,W]).

    dn = ||N_neighbor - N||_2 over channels, dd = |D_neighbor - D| / (mean of the two depths + eps).
    """
    normal, depth = normal.float(), depth.float()
    dn_x = torch.linalg.vector_norm(_dx(normal), dim=1, keepdim=True)
    dn_y = torch.linalg.vector_norm(_dy(normal), dim=1, keepdim=True)
    dd_x = _dx(depth).abs() / (0.5 * (depth[..., 1:] + depth[..., :-1]) + eps)
    dd_y = _dy(depth).abs() / (0.5 * (depth[..., 1:, :] + depth[..., :-1, :]) + eps)
    return torch.exp(-k_n * dn_x - k_d * dd_x), torch.exp(-k_n * dn_y - k_d * dd_y)


def edge_aware_gradient_loss(pred, target, normal, depth, k_n=4.0, k_d=10.0):
    """Gradient MATCHING: mean(w * |d pred - d target|) over x / y finite differences, w from edge_weights().

    The target is the other seed's NOISY frame and w is ~1 on smooth surfaces, so this pulls the prediction's gradients towards
    the target's noise gradients exactly where the signal is flat. It has no |d pred| penalty, hence it is not a smoothness
    prior: raising its weight does not smooth the prediction (see edge_aware_smoothness_loss for that).
    """
    w_x, w_y = edge_weights(normal, depth, k_n, k_d)
    pred, target = pred.float(), target.float()
    loss_x = (w_x * (_dx(pred) - _dx(target)).abs()).mean()
    loss_y = (w_y * (_dy(pred) - _dy(target)).abs()).mean()
    return 0.5 * (loss_x + loss_y)


def edge_aware_smoothness_loss(pred, normal, depth, k_n=4.0, k_d=10.0, sigma_r=0.1):
    """Edge-aware, edge-preserving total variation of the prediction: mean(w * |d pred|), a bilateral-style smoothness prior.

    w = exp(-k_n dn - k_d dd) (geometry guide from the view-space normal / depth: ~1 on smooth surfaces, ~0 across silhouettes
    and creases) * exp(-|d pred| / sigma_r) (range guide, mean over colour channels, no gradient: steep steps the prediction
    itself has, e.g. shadow or mirror-reflection boundaries, are barely penalised, so only shallow ripples, i.e. the
    low-frequency mottling, are flattened). sigma_r is in log-irradiance units; 0 / None switches the range guide off.
    Like any TV prior it removes local extrema of small amplitude, so keep its weight small.
    """
    w_x, w_y = edge_weights(normal, depth, k_n, k_d)
    pred = pred.float()
    g_x, g_y = _dx(pred), _dy(pred)
    if sigma_r:
        w_x = w_x * torch.exp(-g_x.detach().abs().mean(1, keepdim=True) / sigma_r)
        w_y = w_y * torch.exp(-g_y.detach().abs().mean(1, keepdim=True) / sigma_r)
    return 0.5 * ((w_x * g_x.abs()).mean() + (w_y * g_y.abs()).mean())


def temporal_loss(pred, prev_warped, mask):
    """mean(mask * |pred - prev_warped|); mask [B,1,H,W] broadcasts over channels and gets no gradient."""
    return (mask.detach().float() * (pred.float() - prev_warped.float()).abs()).mean()


def relative_l2(pred_lin, target_lin, eps=1e-2):
    """Noise2Noise HDR loss (Lehtinen et al. 2018): mean (f - y)^2 / (stopgrad(f)^2 + eps) on linear radiance.

    The weight does not depend on the target, so the minimiser of E[w (f - y)^2] is E[y]: the MEAN of the noisy samples
    (L1 gives their median), while the relative weighting keeps bright pixels from dominating the gradient.
    """
    return ((pred_lin - target_lin).square() / (pred_lin.detach().square() + eps)).mean()


def symmetric_relative_l2(pred_a, pred_b, noisy_a, noisy_b, albedo, guard, demod_eps, clamp, eps=1e-2):
    """Cross-seed relative L2 on re-modulated linear radiance C = expm1(I) * (A_safe + demod_eps); targets are clamped at `clamp`.

    The clamp only tames rare fireflies: at 1 SPP the tail carries real energy, so it has to be high (see configs/default.yaml).
    """
    lin = lambda x: remodulate(x.float(), albedo.float(), guard.float(), demod_eps)
    return 0.5 * (relative_l2(lin(pred_a), lin(noisy_b).clamp(max=clamp), eps)
                  + relative_l2(lin(pred_b), lin(noisy_a).clamp(max=clamp), eps))


# --------------------------------------------------------------------------- #
# combined loss
# --------------------------------------------------------------------------- #
class LuminaLoss(nn.Module):
    """Weighted sum of the radiance, edge-gradient and temporal terms (+ the optional relative-L2 term), all float32 scalars."""

    def __init__(self, weights=None, k_n=4.0, k_d=10.0, target_clamp=100.0, rel_l2_eps=1e-2, smooth_sigma=0.1):
        super().__init__()
        weights = DEFAULT_WEIGHTS if weights is None else weights
        self.weights = {k: float(weights[k]) for k in DEFAULT_WEIGHTS}
        self.weights.update({k: float(weights[k]) for k in OPTIONAL_WEIGHTS if k in weights})
        self.k_n, self.k_d = k_n, k_d
        self.target_clamp, self.rel_l2_eps, self.smooth_sigma = float(target_clamp), float(rel_l2_eps), smooth_sigma

    @property
    def uses_remod(self):
        """True when the relative-L2 term is on, i.e. forward() needs remod=(albedo, guard, demod_eps)."""
        return self.weights.get("radiance_rel_l2", 0.0) > 0.0

    @property
    def uses_smooth(self):
        return self.weights.get("edge_smooth", 0.0) > 0.0

    @classmethod
    def from_config(cls, training_cfg):
        return cls(weights=training_cfg["loss_weights"], target_clamp=training_cfg.get("target_clamp", 100.0),
                   rel_l2_eps=training_cfg.get("rel_l2_eps", 1e-2), smooth_sigma=training_cfg.get("smooth_sigma", 0.1))

    def forward(self, pred_a, pred_b, noisy_a, noisy_b, normal, depth, temporal=None, remod=None):
        """temporal: None, or (prev_warped_a, prev_warped_b, mask) = each run's previous prediction warped onto t.
        remod: (albedo, guard, demod_eps) of this frame, required only when the relative-L2 term is on.

        Returns {"total", "radiance_l1", "edge_gradient", "temporal"} (+ "radiance_rel_l2" / "edge_smooth" when they are on);
        "temporal" is 0 when temporal is None.
        """
        l1 = symmetric_n2n_l1(pred_a, pred_b, noisy_a, noisy_b)
        edge = 0.5 * (edge_aware_gradient_loss(pred_a, noisy_b, normal, depth, self.k_n, self.k_d)
                      + edge_aware_gradient_loss(pred_b, noisy_a, normal, depth, self.k_n, self.k_d))
        if temporal is None:
            temp = torch.zeros_like(l1)
        else:
            prev_a, prev_b, mask = temporal
            temp = 0.5 * (temporal_loss(pred_a, prev_a, mask) + temporal_loss(pred_b, prev_b, mask))
        w = self.weights
        total = w["radiance_l1"] * l1 + w["edge_gradient"] * edge + w["temporal"] * temp
        out = {"radiance_l1": l1, "edge_gradient": edge, "temporal": temp}
        if self.uses_remod:
            if remod is None:
                raise ValueError("radiance_rel_l2 is enabled: pass remod=(albedo, guard, demod_eps)")
            out["radiance_rel_l2"] = symmetric_relative_l2(pred_a, pred_b, noisy_a, noisy_b, *remod, clamp=self.target_clamp,
                                                          eps=self.rel_l2_eps)
            total = total + w["radiance_rel_l2"] * out["radiance_rel_l2"]
        if self.uses_smooth:
            out["edge_smooth"] = 0.5 * (edge_aware_smoothness_loss(pred_a, normal, depth, self.k_n, self.k_d, self.smooth_sigma)
                                        + edge_aware_smoothness_loss(pred_b, normal, depth, self.k_n, self.k_d, self.smooth_sigma))
            total = total + w["edge_smooth"] * out["edge_smooth"]
        return {"total": total, **out}
