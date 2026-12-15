"""LuminaRT Noise2Noise losses (blueprint Phase 2).

All radiance tensors are log-demodulated, log(1 + max(C / (albedo + eps), 0)), shape [B, C, H, W].  The recurrent
model runs once on the seedA sequence (pred_a) and once on seedB (pred_b); each prediction is supervised by the
OTHER seed's noisy frame, whose Monte Carlo noise is independent of the model input.

    radiance_l1    mean |pred - noisy_other_seed|, symmetrised over the two seeds
    edge_gradient  mismatch of the finite differences (dx, dy), weighted by normal/depth smoothness: ~1 on smooth
                   surfaces (shadow boundaries stay sharp), ~0 across silhouettes / creases
    temporal       mean |mask * (pred - prev_warped)|, flicker penalty against the motion-vector-warped history

Every loss is computed in float32 (inputs are cast), so FP16 autocast training cannot overflow.

Usage:
    criterion = LuminaLoss.from_config(cfg["training"])
    out = criterion(pred_a, pred_b, noisy_a, noisy_b, normal, depth, temporal=(prev_a, prev_b, mask))
    out["total"].backward()
"""
import torch
import torch.nn as nn

DEFAULT_WEIGHTS = {"radiance_l1": 1.0, "edge_gradient": 0.25, "temporal": 0.5}   # configs/default.yaml training.loss_weights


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
    w_x, w_y = edge_weights(normal, depth, k_n, k_d)
    pred, target = pred.float(), target.float()
    loss_x = (w_x * (_dx(pred) - _dx(target)).abs()).mean()
    loss_y = (w_y * (_dy(pred) - _dy(target)).abs()).mean()
    return 0.5 * (loss_x + loss_y)


def temporal_loss(pred, prev_warped, mask):
    """mean(mask * |pred - prev_warped|); mask [B,1,H,W] broadcasts over channels and gets no gradient."""
    return (mask.detach().float() * (pred.float() - prev_warped.float()).abs()).mean()


# --------------------------------------------------------------------------- #
# combined loss
# --------------------------------------------------------------------------- #
class LuminaLoss(nn.Module):
    """Weighted sum of the radiance, edge-gradient and temporal terms (all float32 scalars)."""

    def __init__(self, weights=None, k_n=4.0, k_d=10.0):
        super().__init__()
        weights = DEFAULT_WEIGHTS if weights is None else weights
        self.weights = {k: float(weights[k]) for k in DEFAULT_WEIGHTS}
        self.k_n, self.k_d = k_n, k_d

    @classmethod
    def from_config(cls, training_cfg):
        return cls(weights=training_cfg["loss_weights"])

    def forward(self, pred_a, pred_b, noisy_a, noisy_b, normal, depth, temporal=None):
        """temporal: None, or (prev_warped_a, prev_warped_b, mask) = each run's previous prediction warped onto t.

        Returns {"total", "radiance_l1", "edge_gradient", "temporal"}; "temporal" is 0 when temporal is None.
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
        return {"total": total, "radiance_l1": l1, "edge_gradient": edge, "temporal": temp}
