"""LuminaRT recurrent U-Net denoiser (blueprint section 5, Phase 2).

Single-frame network; the recurrence lives in the caller, which feeds the previous denoised frame
(motion-warped) back in as `history`.

Input  x [B, 14, H, W]:
    [0:3]   current noisy log-demodulated radiance
    [3:6]   motion-warped previous denoised log-irradiance (history)
    [6:7]   disocclusion mask M in [0, 1]  (1 = history valid, 0 = disoccluded -> discard history)
    [7:10]  view-space normal
    [10:11] normalised depth
    [11:14] albedo
Output [B, 3, H, W] = base + delta, where base = M * history + (1 - M) * noisy and delta is predicted by the U-Net.
The output head is zero-initialised, so the untrained network returns exactly `base`; the other convs use He init.

Architecture (3x3 convs with bias, LeakyReLU(0.1), no normalisation layers):
    encoder     4 x DoubleConv 14 -> 32 -> 48 -> 64 -> 80, AvgPool2d(2) after each (skip taken before the pool)
    bottleneck  DoubleConv 80 -> 96 at 1/16 resolution
    decoder     4 x [bilinear x2 -> concat skip -> DoubleConv]: 176 -> 80, 144 -> 64, 112 -> 48, 80 -> 32
    head        Conv 3x3 32 -> 3

Parameters: 775,523 (encoder 216,448 + bottleneck 152,256 + decoder 405,952 + head 867); the blueprint's "~1.2M"
is only an estimate, this channel plan computes to 0.78M.
forward() accepts any H, W >= 1: it pads up to a multiple of 16 (reflect, replicate if the pad would be >= the
dimension) and crops the output back to the input size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    """Conv3x3 -> LeakyReLU -> Conv3x3 -> LeakyReLU."""

    def __init__(self, in_channels, out_channels, negative_slope):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(negative_slope),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(negative_slope),
        )


class LuminaRTNet(nn.Module):
    """U-Net returning `base + delta` for a [B, 14, H, W] input (layout in the module docstring).

    775,523 parameters with the default arguments.
    """

    def __init__(self, in_channels=14, out_channels=3, base_channels=32, channel_multipliers=(1, 1.5, 2, 2.5, 3),
                 negative_slope=0.1):
        super().__init__()
        ch = [round(base_channels * m) for m in channel_multipliers]   # [32, 48, 64, 80, 96]
        self.divisor = 2 ** (len(ch) - 1)                              # total downsampling = 16

        enc_in = [in_channels] + ch[:-2]
        self.encoder = nn.ModuleList(DoubleConv(i, o, negative_slope) for i, o in zip(enc_in, ch[:-1]))
        self.bottleneck = DoubleConv(ch[-2], ch[-1], negative_slope)
        # deepest block first: upsampled features (ch[i + 1]) are concatenated with the skip (ch[i])
        self.decoder = nn.ModuleList(
            DoubleConv(ch[i + 1] + ch[i], ch[i], negative_slope) for i in reversed(range(len(ch) - 1)))
        self.head = nn.Conv2d(ch[0], out_channels, 3, padding=1)
        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        for m in self.modules():   # He init for LeakyReLU nets; PyTorch's default shrinks activations ~20x over 20 convs
            if isinstance(m, nn.Conv2d) and m is not self.head:
                nn.init.kaiming_normal_(m.weight, a=negative_slope, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)   # residual learning: delta == 0 at init
        nn.init.zeros_(self.head.bias)

    @classmethod
    def from_config(cls, model_cfg):
        """Build from the `model:` section of configs/default.yaml."""
        return cls(in_channels=model_cfg["in_channels"], out_channels=model_cfg["out_channels"],
                   base_channels=model_cfg["base_channels"], channel_multipliers=model_cfg["channel_multipliers"])

    def forward(self, x):
        h, w = x.shape[-2:]
        base = x[:, 6:7] * x[:, 3:6] + (1.0 - x[:, 6:7]) * x[:, 0:3]

        pad_h, pad_w = -h % self.divisor, -w % self.divisor   # bottom/right pad up to the next multiple of 16
        if pad_h or pad_w:
            mode = "reflect" if pad_h < h and pad_w < w else "replicate"   # reflect needs pad < dimension
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for block, skip in zip(self.decoder, reversed(skips)):
            x = block(torch.cat([self.up(x), skip], dim=1))

        delta = self.head(x)
        if pad_h or pad_w:
            delta = delta[..., :h, :w]
        return base + delta


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
