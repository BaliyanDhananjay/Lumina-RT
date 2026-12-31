"""Differentiable motion-vector warping and the disocclusion mask (blueprint stage 4).

Conventions (locked in on the real dataset with data_gen/mvcheck.py and a 1,400-pair audit):
  * Blender's Vector pass is (prev_dx, prev_dy, next_dx, next_dy) in pixels with y pointing UP.
  * Backward reprojection samples the previous frame at (x + prev_dx, y - prev_dy) in top-down pixel coordinates.
  * "flow" in this module is that displacement in the image frame (+x right, +y down): flow = (prev_dx, -prev_dy),
    from a pixel of frame t to its position in frame t-1. Everything downstream (dataset, augmentation, runtime)
    works with this flow; `blender_vector_to_flow` is the only place the y sign is flipped.
  * Pixel centres sit at i + 0.5, so the normalised grid for F.grid_sample(align_corners=False) is
    2 * (i + 0.5 + flow) / size - 1.

Warping is always computed in float32 so FP16 autocast cannot quantise the sampling grid.
"""
import torch
import torch.nn.functional as F

ALPHA = 10.0  # depth-disocclusion sharpness: a 10% relative depth jump gives exp(-1) ~ 0.37
EPS = 1e-3    # configs/default.yaml data.epsilon


def blender_vector_to_flow(vector):
    """Blender Vector pass [..., 2 or 4, H, W] -> image-frame flow [..., 2, H, W] = (prev_dx, -prev_dy)."""
    return torch.stack((vector[..., 0, :, :], -vector[..., 1, :, :]), dim=-3)


def flow_to_grid(flow):
    """Flow [B, 2, H, W] (pixels) -> sampling grid [B, H, W, 2] in [-1, 1] for grid_sample(align_corners=False)."""
    _, _, h, w = flow.shape
    xs = torch.arange(w, device=flow.device, dtype=torch.float32) + 0.5
    ys = torch.arange(h, device=flow.device, dtype=torch.float32) + 0.5
    gx = 2.0 * (xs[None, None, :] + flow[:, 0].float()) / w - 1.0
    gy = 2.0 * (ys[None, :, None] + flow[:, 1].float()) / h - 1.0
    return torch.stack((gx, gy), dim=-1)


def warp(image, flow, padding_mode="border", grid=None):
    """Bilinearly sample image [B, C, H, W] at (x + flow_x, y + flow_y); returns float32. `grid`: flow_to_grid(flow), if already built."""
    return F.grid_sample(image.float(), flow_to_grid(flow) if grid is None else grid, mode="bilinear", padding_mode=padding_mode,
                         align_corners=False)


def warp_blender(image, vector, padding_mode="border"):
    """Warp with the raw Blender Vector pass (applies the (x + prev_dx, y - prev_dy) rule)."""
    return warp(image, blender_vector_to_flow(vector), padding_mode)


def in_bounds(flow, grid=None):
    """[B, 1, H, W] float mask, 1 where (x + flow_x, y + flow_y) falls inside the previous frame."""
    inside = ((flow_to_grid(flow) if grid is None else grid).abs() <= 1.0).all(dim=-1)
    return inside.unsqueeze(1).float()


def disocclusion_mask(depth, normal, prev_depth, prev_normal, flow, alpha=ALPHA, eps=EPS):
    """M_t = in_bounds * exp(-alpha |D_t - D_{t-1}^w - shift| / (D_t + eps)) * max(0, N_t . N_{t-1}^w)^2, in [0, 1].

    depth: [B, 1, H, W] normalised depth (sky = 1), normal: [B, 3, H, W] unit view-space normals (0 on sky).
    M -> 0 where geometry newly appears (depth jump, normal change) or the history lies outside the frame.
    Where sky meets sky the normal term is 1 (nothing to disocclude) and sky meeting geometry gives 0; the depth term still
    applies to sky pixels, whose depth difference is 0, so there M = exp(-alpha |shift| / (1 + eps)), slightly below 1.

    Depth is measured along the camera axis, so when the camera translates every static surface changes depth by
    about the same amount. `shift` is the per-image median of D_t - D_{t-1}^w over valid geometry; removing it keeps
    static surfaces at M ~ 1 (without it, forward camera motion alone drove the median mask on static geometry to
    ~0.58) while moving objects and disoccluded regions still stand out.
    """
    return reproject(None, depth, normal, prev_depth, prev_normal, flow, alpha, eps)[1]


def reproject(history, depth, normal, prev_depth, prev_normal, flow, alpha=ALPHA, eps=EPS):
    """Warp the previous denoised frame and compute its disocclusion mask -> (history_warped, mask); history may be None.

    One sampling grid and ONE grid_sample for history, previous depth and previous normal together: bilinear sampling treats
    every channel independently, so this is bit-identical to warping them one by one, but it launches a fraction of the
    kernels (the runtime engine calls this every frame).
    """
    depth, normal = depth.float(), normal.float()
    grid = flow_to_grid(flow)
    stack = [prev_depth.float(), prev_normal.float()] if history is None else [history.float(), prev_depth.float(), prev_normal.float()]
    warped = warp(torch.cat(stack, dim=1), flow, grid=grid)
    c = 0 if history is None else history.shape[1]
    d_w, n_w = warped[:, c:c + 1], warped[:, c + 1:]
    inside = in_bounds(flow, grid)
    sky_t = normal.norm(dim=1, keepdim=True) < 0.5
    sky_w = n_w.norm(dim=1, keepdim=True) < 0.5  # bilinear blending towards sky shrinks the norm
    n_dot = (normal * F.normalize(n_w, dim=1, eps=1e-6)).sum(1, keepdim=True).clamp(min=0.0) ** 2
    n_term = torch.where(sky_t | sky_w, (sky_t & sky_w).float(), n_dot)

    diff = depth - d_w
    valid = (~(sky_t | sky_w)) & (inside > 0)
    medians = []
    for b in range(diff.shape[0]):
        sel = diff[b][valid[b]]  # boolean indexing syncs once; its size then tells whether there is any valid pixel
        medians.append(sel.median() if sel.numel() else diff.new_zeros(()))
    shift = torch.stack(medians).view(-1, 1, 1, 1)
    d_term = torch.exp(-alpha * (diff - shift).abs() / (depth + eps))
    return (None if history is None else warped[:, :c]), inside * d_term * n_term
