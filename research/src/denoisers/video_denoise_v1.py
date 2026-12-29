#!/usr/bin/env python3
"""VideoDenoiseNetV1: Ultra-lightweight temporal recursive video denoiser
tailored for SM8650 Hexagon HTP v75 real-time 1080p@30fps inference.

I/O Contract (single-shot full-frame 1080p after PixelUnshuffle(2), no tiling):
  - input_curr : [1, 12, 540, 960] NCHW float32 in [0, 1] BT.2020 HLG10 space
  - input_prev : [1, 12, 540, 960] NCHW float32 in [0, 1] BT.2020 HLG10 space
  - output_curr: [1, 12, 540, 960] NCHW float32

100% HTP v75 native ops:
  Conv2d (1x1, DW 3x3), ConvTranspose2d (2x2 s=2), ReLU, Sigmoid, Add, Sub, Mul, Concat.

Note on resolution divisibility:
  540 = 4 * 135 (odd at 1/8 scale), 960 = 4 * 240.
  We strictly use 3 scales (2 stride-2 downsamples: 540x960 -> 270x480 -> 135x240)
  so ConvTranspose2d(k=2, s=2) reconstructs exact dimensions with zero padding.
"""

from __future__ import annotations

import argparse
from typing import Tuple

import torch
import torch.nn as nn


class DWSepConv(nn.Module):
    """Depthwise-separable conv block (DW kxk + PW 1x1 + optional ReLU)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        relu: bool = True,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.act = nn.ReLU(inplace=False) if relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.pw(self.dw(x)))


class DWResBlock(nn.Module):
    """Lightweight residual block using two DW-Sep 3x3 convs."""

    def __init__(self, ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv0 = DWSepConv(ch, ch, kernel_size=kernel_size, stride=1, relu=True)
        self.conv1 = DWSepConv(ch, ch, kernel_size=kernel_size, stride=1, relu=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv1(self.conv0(x))


class VideoDenoiseNetV1(nn.Module):
    """EMVD-inspired temporal recursive denoiser with 3-scale DW-Sep U-Net."""

    def __init__(
        self,
        in_ch: int = 12,
        channels: Tuple[int, int, int] = (16, 32, 64),
        num_mid_blocks: int = 2,
        residual_mode: bool = False,
        max_delta: float = 0.15,
    ) -> None:
        super().__init__()
        if len(channels) != 3:
            raise ValueError(f"Expected 3 channel widths, got {channels}")
        c0, c1, c2 = int(channels[0]), int(channels[1]), int(channels[2])
        self.in_ch = int(in_ch)
        self.channels = (c0, c1, c2)
        self.num_mid_blocks = int(num_mid_blocks)
        self.residual_mode = bool(residual_mode)
        self.max_delta = float(max_delta)

        # 1. Lightweight temporal fusion / anti-ghosting gate (EMVD-style)
        self.stem = DWSepConv(in_ch * 2, c0, kernel_size=3, stride=1, relu=True)
        self.alpha_head = nn.Conv2d(c0, in_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.alpha_act = nn.Sigmoid()

        # 2. 3-scale ultra-light U-Net refinement (540x960 -> 270x480 -> 135x240)
        self.e0 = DWSepConv(c0 + in_ch, c0, kernel_size=3, stride=1, relu=True)

        self.down1 = DWSepConv(c0, c1, kernel_size=3, stride=2, relu=True)
        self.e1_block = DWResBlock(c1, kernel_size=3)

        self.down2 = DWSepConv(c1, c2, kernel_size=3, stride=2, relu=True)
        self.mid = nn.Sequential(*[DWResBlock(c2, kernel_size=3) for _ in range(num_mid_blocks)])

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2, padding=0, bias=True)
        self.d1_block = DWResBlock(c1, kernel_size=3)

        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2, padding=0, bias=True)
        self.d0_block = DWResBlock(c0, kernel_size=3)

        self.res_out = DWSepConv(c0, in_ch, kernel_size=3, stride=1, relu=False)

    @staticmethod
    def apply_residual(curr: torch.Tensor, delta: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Apply bounded residual in 10-bit / FP32 HLG10 domain."""
        return torch.clamp(curr + float(alpha) * delta, 0.0, 1.0)

    def forward(self, input_curr: torch.Tensor, input_prev: torch.Tensor) -> torch.Tensor:
        # Temporal fusion with learned anti-ghosting gate
        cat = torch.cat([input_curr, input_prev], dim=1)
        feat = self.stem(cat)
        alpha = self.alpha_act(self.alpha_head(feat))
        temporal_delta = (1.0 - alpha) * (input_prev - input_curr)
        fused = input_curr + temporal_delta

        # 3-scale spatial-temporal residual refinement
        e0 = self.e0(torch.cat([feat, fused], dim=1))
        e1 = self.e1_block(self.down1(e0))
        e2 = self.mid(self.down2(e1))

        d1 = self.d1_block(self.up1(e2) + e1)
        d0 = self.d0_block(self.up0(d1) + e0)
        res = self.res_out(d0)
        if self.residual_mode:
            return torch.clamp(temporal_delta + res, -self.max_delta, self.max_delta)
        return fused + res


def estimate_macs(model: VideoDenoiseNetV1, h: int = 540, w: int = 960) -> int:
    """Compute exact Conv2d / ConvTranspose2d MACs via forward hooks."""
    total_macs = 0
    hooks = []

    def _hook(m: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        nonlocal total_macs
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = m.kernel_size
            c_in = m.in_channels
            g = m.groups
            macs = h_out * w_out * c_out * (c_in // g) * k_h * k_w
            total_macs += int(macs)

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(_hook))

    x0 = torch.zeros(1, model.in_ch, h, w)
    x1 = torch.zeros(1, model.in_ch, h, w)
    with torch.no_grad():
        y = model(x0, x1)
    assert tuple(y.shape) == (1, model.in_ch, h, w), f"Unexpected output shape: {tuple(y.shape)}"

    for hk in hooks:
        hk.remove()
    return total_macs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=str, default="16,32,64")
    parser.add_argument("--mid-blocks", type=int, default=2)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--residual-mode", action="store_true")
    parser.add_argument("--max-delta", type=float, default=0.15)
    args = parser.parse_args()

    ch = tuple(int(x.strip()) for x in args.channels.split(","))
    net = VideoDenoiseNetV1(
        in_ch=12,
        channels=ch,
        num_mid_blocks=args.mid_blocks,
        residual_mode=args.residual_mode,
        max_delta=args.max_delta,
    ).eval()
    n_params = sum(p.numel() for p in net.parameters())
    macs = estimate_macs(net, h=args.height, w=args.width)
    with torch.no_grad():
        x0 = torch.rand(1, 12, args.height, args.width)
        x1 = torch.rand(1, 12, args.height, args.width)
        y = net(x0, x1)
    print(
        f"[OK] VideoDenoiseNetV1 channels={ch} mid_blocks={args.mid_blocks} "
        f"res={args.residual_mode}(D={args.max_delta}) "
        f"in=2x(1,12,{args.height},{args.width}) out={tuple(y.shape)} "
        f"out_range=[{float(y.min()):.4f},{float(y.max()):.4f}] "
        f"params={n_params:,} GMACs={macs / 1e9:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
