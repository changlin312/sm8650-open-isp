#!/usr/bin/env python3
"""PMRID-HP3-v2: High-capacity, strictly non-generative RAW Bayer denoiser
tailored for Snapdragon 8 Gen 3 Hexagon HTP v75 (8 MB VTCM, W8A16).

Compared to PMRID v1 (919K params, 1.17 GMACs, 1.07 ms/tile):
  - 2x wider stem & encoder (32 -> 96 -> 192 -> 384 -> 512, mid_channels = out // 2)
  - 3x wider bottleneck & decoder (192 -> 128 -> 96 -> 64 -> 32) with 2 residual blocks/stage
  - 100% HVX/HMX native ops (Conv2d, DepthwiseConv2d, ConvTranspose2d, ReLU, Add)
  - Drop-in [1, 4, 256, 256] NCHW uFxp_16 K-Sigma I/O contract (zero engine ABI change)
"""

from __future__ import annotations

from collections import OrderedDict
import torch
import torch.nn as nn


def conv2d_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    padding: int,
    is_separable: bool = False,
    has_relu: bool = False,
) -> nn.Sequential:
    modules: OrderedDict[str, nn.Module] = OrderedDict()
    if is_separable:
        modules["depthwise"] = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            padding,
            groups=in_channels,
            bias=False,
        )
        modules["pointwise"] = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
    else:
        modules["conv"] = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            bias=True,
        )
    if has_relu:
        modules["relu"] = nn.ReLU(inplace=False)
    return nn.Sequential(modules)


class EncoderBlockV2(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = conv2d_block(
            in_channels, mid_channels, kernel_size=5, stride=stride, padding=2, is_separable=True, has_relu=True
        )
        self.conv2 = conv2d_block(
            mid_channels, out_channels, kernel_size=5, stride=1, padding=2, is_separable=True, has_relu=False
        )
        self.proj: nn.Module = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else conv2d_block(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, is_separable=True, has_relu=False
            )
        )
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv2(self.conv1(x)) + self.proj(x))


def encoder_stage_v2(in_channels: int, out_channels: int, num_blocks: int) -> nn.Sequential:
    mid = max(32, out_channels // 2)
    blocks = [EncoderBlockV2(in_channels, mid, out_channels, stride=2)]
    for _ in range(num_blocks - 1):
        blocks.append(EncoderBlockV2(out_channels, mid, out_channels, stride=1))
    return nn.Sequential(*blocks)


class DecoderBlockV2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv0 = conv2d_block(
            channels, channels, kernel_size=kernel_size, stride=1, padding=pad, is_separable=True, has_relu=True
        )
        self.conv1 = conv2d_block(
            channels, channels, kernel_size=kernel_size, stride=1, padding=pad, is_separable=True, has_relu=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv1(self.conv0(x))


class DecoderStageV2(nn.Module):
    def __init__(self, in_channels: int, skip_in_channels: int, out_channels: int, num_blocks: int = 2):
        super().__init__()
        self.decode_conv = nn.Sequential(*[DecoderBlockV2(in_channels, kernel_size=3) for _ in range(num_blocks)])
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, padding=0)
        self.proj_conv = conv2d_block(
            skip_in_channels, out_channels, kernel_size=3, stride=1, padding=1, is_separable=True, has_relu=True
        )

    def forward(self, inp: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(self.decode_conv(inp))
        y = self.proj_conv(skip)
        return x + y


class PMRIDv2Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = conv2d_block(4, 32, kernel_size=3, stride=1, padding=1, is_separable=False, has_relu=True)
        self.enc1 = encoder_stage_v2(32, 96, num_blocks=2)
        self.enc2 = encoder_stage_v2(96, 192, num_blocks=3)
        self.enc3 = encoder_stage_v2(192, 384, num_blocks=4)
        self.enc4 = encoder_stage_v2(384, 512, num_blocks=4)

        self.encdec = conv2d_block(512, 192, kernel_size=3, stride=1, padding=1, is_separable=True, has_relu=True)
        self.dec1 = DecoderStageV2(192, skip_in_channels=384, out_channels=128, num_blocks=2)
        self.dec2 = DecoderStageV2(128, skip_in_channels=192, out_channels=96, num_blocks=2)
        self.dec3 = DecoderStageV2(96, skip_in_channels=96, out_channels=64, num_blocks=2)
        self.dec4 = DecoderStageV2(64, skip_in_channels=32, out_channels=32, num_blocks=2)

        self.out0 = nn.Sequential(DecoderBlockV2(32, kernel_size=3), DecoderBlockV2(32, kernel_size=3))
        self.out1 = conv2d_block(32, 4, kernel_size=3, stride=1, padding=1, is_separable=False, has_relu=False)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        c0 = self.conv0(inp)
        c1 = self.enc1(c0)
        c2 = self.enc2(c1)
        c3 = self.enc3(c2)
        c4 = self.enc4(c3)

        c5 = self.encdec(c4)
        u3 = self.dec1(c5, c3)
        u2 = self.dec2(u3, c2)
        u1 = self.dec3(u2, c1)
        x = self.dec4(u1, c0)

        x = self.out1(self.out0(x))
        return inp + x


if __name__ == "__main__":
    net = PMRIDv2Network()
    n_params = sum(p.numel() for p in net.parameters())
    x = torch.randn(1, 4, 256, 256)
    with torch.no_grad():
        y = net(x)
    print(f"PMRIDv2Network params={n_params:,} out={tuple(y.shape)}")
