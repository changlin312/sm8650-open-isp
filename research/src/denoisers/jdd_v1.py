#!/usr/bin/env python3
"""JDD-HP3-v1: Non-generative Joint Denoise + Demosaic network (Bayer -> Linear RGB)
tailored for Snapdragon 8 Gen 3 Hexagon HTP v75 (8 MB VTCM, W8A16).

Input : [1, 4, 256, 256] NCHW K-Sigma transformed canonical RGGB [R, Gr, Gb, B]
Output: [1, 3, 512, 512] NCHW K-Sigma transformed Linear Camera RGB [R, G, B]

Architecture:
  - Half-res U-Net backbone (256x256) reusing PMRIDv2Network blocks (conv0..dec3)
    so weights can be warm-started from pmrid_hp3_v2_best.pth.
  - Exact frozen BilinearDemosaicSkip (Conv2d 4->12 k=3 + PixelShuffle(2)) with
    power-of-2 weights {0, 0.25, 0.5, 1.0} (zero INT8 weight quantization error,
    exact affine equivariance in K-Sigma space).
  - Half-res (256x256) sub-pixel residual demosaic refinement head (configurable
    head_ch and num_head_blocks) to stay fully inside 8 MB VTCM and target
    2.5-3.5 ms/tile on SM8650 HTP v75.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from denoisers.pmrid_v2 import (
    DecoderBlockV2,
    DecoderStageV2,
    conv2d_block,
    encoder_stage_v2,
)


def _build_bilinear_rggb_kernel() -> torch.Tensor:
    """Build exact bilinear demosaic conv weight [12, 4, 3, 3] for PixelShuffle(2) CRD mode.

    Input channels : 0=R, 1=Gr, 2=Gb, 3=B (canonical RGGB quad at (r, c))
    Output channels: PixelShuffle(2) CRD order:
      out[0..3]  = R sub-pixels (tl, tr, bl, br)
      out[4..7]  = G sub-pixels (tl, tr, bl, br)
      out[8..11] = B sub-pixels (tl, tr, bl, br)

    In the 2x2 quad centered at (1, 1):
      tl = (2r,   2c)   -> R site
      tr = (2r,   2c+1) -> Gr site
      bl = (2r+1, 2c)   -> Gb site
      br = (2r+1, 2c+1) -> B site
    """
    w = torch.zeros(12, 4, 3, 3, dtype=torch.float32)

    # R channel (out 0..3)
    w[0, 0, 1, 1] = 1.0
    w[1, 0, 1, 1] = 0.5
    w[1, 0, 1, 2] = 0.5
    w[2, 0, 1, 1] = 0.5
    w[2, 0, 2, 1] = 0.5
    w[3, 0, 1, 1] = 0.25
    w[3, 0, 1, 2] = 0.25
    w[3, 0, 2, 1] = 0.25
    w[3, 0, 2, 2] = 0.25

    # G channel (out 4..7)
    w[4, 1, 1, 0] = 0.25  # Gr left
    w[4, 1, 1, 1] = 0.25  # Gr right
    w[4, 2, 0, 1] = 0.25  # Gb top
    w[4, 2, 1, 1] = 0.25  # Gb bottom
    w[5, 1, 1, 1] = 1.0   # Gr center
    w[6, 2, 1, 1] = 1.0   # Gb center
    w[7, 1, 1, 1] = 0.25  # Gr top
    w[7, 1, 2, 1] = 0.25  # Gr bottom
    w[7, 2, 1, 1] = 0.25  # Gb left
    w[7, 2, 1, 2] = 0.25  # Gb right

    # B channel (out 8..11)
    w[8, 3, 0, 0] = 0.25
    w[8, 3, 0, 1] = 0.25
    w[8, 3, 1, 0] = 0.25
    w[8, 3, 1, 1] = 0.25
    w[9, 3, 0, 1] = 0.5
    w[9, 3, 1, 1] = 0.5
    w[10, 3, 1, 0] = 0.5
    w[10, 3, 1, 1] = 0.5
    w[11, 3, 1, 1] = 1.0

    return w


class BilinearDemosaicSkip(nn.Module):
    """Frozen exact bilinear RGGB -> RGB demosaic skip using Conv2d + PixelShuffle(2)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 12, kernel_size=3, stride=1, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(_build_bilinear_rggb_kernel())
        for p in self.conv.parameters():
            p.requires_grad_(False)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(inp))


class JDDNetV1(nn.Module):
    """Joint Denoise + Demosaic U-Net with half-resolution sub-pixel refinement head."""

    def __init__(self, head_ch: int = 48, num_head_blocks: int = 4):
        super().__init__()
        self.head_ch = int(head_ch)
        self.num_head_blocks = int(num_head_blocks)

        # Half-res U-Net backbone (256x256) matching PMRIDv2Network for conv0..dec3
        self.conv0 = conv2d_block(4, 32, kernel_size=3, stride=1, padding=1, is_separable=False, has_relu=True)
        self.enc1 = encoder_stage_v2(32, 96, num_blocks=2)
        self.enc2 = encoder_stage_v2(96, 192, num_blocks=3)
        self.enc3 = encoder_stage_v2(192, 384, num_blocks=4)
        self.enc4 = encoder_stage_v2(384, 512, num_blocks=4)

        self.encdec = conv2d_block(512, 192, kernel_size=3, stride=1, padding=1, is_separable=True, has_relu=True)
        self.dec1 = DecoderStageV2(192, skip_in_channels=384, out_channels=128, num_blocks=2)
        self.dec2 = DecoderStageV2(128, skip_in_channels=192, out_channels=96, num_blocks=2)
        self.dec3 = DecoderStageV2(96, skip_in_channels=96, out_channels=64, num_blocks=2)
        self.dec4 = DecoderStageV2(64, skip_in_channels=32, out_channels=head_ch, num_blocks=2)

        # Half-res (256x256) sub-pixel residual refinement head (stays inside 8 MB VTCM)
        self.out0 = nn.Sequential(*[DecoderBlockV2(head_ch, kernel_size=3) for _ in range(num_head_blocks)])
        self.subpixel_mid = conv2d_block(head_ch, 32, kernel_size=3, stride=1, padding=1, is_separable=False, has_relu=True)
        self.subpixel_out = conv2d_block(32, 12, kernel_size=3, stride=1, padding=1, is_separable=False, has_relu=False)
        self.bilinear_skip = BilinearDemosaicSkip()
        self.final_shuffle = nn.PixelShuffle(2)

    def load_pmrid_v2_backbone(self, ckpt_path: Path) -> tuple[int, int]:
        """Warm-start matching encoder/decoder weights (conv0..dec3) from PMRID-HP3-v2."""
        obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        sd = obj["state_dict"] if (isinstance(obj, dict) and "state_dict" in obj) else obj
        own = self.state_dict()
        loaded = {}
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                loaded[k] = v
        own.update(loaded)
        self.load_state_dict(own, strict=True)
        return len(loaded), len(own)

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

        base_12 = self.bilinear_skip.conv(inp)
        res_12 = self.subpixel_out(self.subpixel_mid(self.out0(x)))
        return self.final_shuffle(base_12 + res_12)


class JDDv1Denoiser:
    """Inference wrapper for JDDNetV1 matching tile_runner contract."""

    def __init__(
        self,
        ckpt_path: Path,
        eld_profile_path: Path,
        device: Optional[torch.device] = None,
        inp_scale: float = 256.0,
        head_ch: int = 48,
        num_head_blocks: int = 4,
    ):
        from eld.noise_synth import HP3ELDNoiseSynthesizer

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            head_ch = int(ckpt.get("head_ch", head_ch))
            num_head_blocks = int(ckpt.get("num_head_blocks", num_head_blocks))
            state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        else:
            state = ckpt
        self.net = JDDNetV1(head_ch=head_ch, num_head_blocks=num_head_blocks).to(self.device)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.eld_synth = HP3ELDNoiseSynthesizer.from_json(eld_profile_path)
        self.inp_scale = float(inp_scale)
        self.ckpt_path = ckpt_path

    @torch.no_grad()
    def denoise_demosaic_bayer_tile(
        self,
        bayer_tile: np.ndarray,
        iso_eff: float,
        cfa: str = "GBRG",
        raw_iso: Optional[float] = None,
        n_eff: float = 1.0,
    ) -> np.ndarray:
        """Denoise & demosaic an even-sized (H, W) Bayer tile -> (H, W, 3) Linear Camera RGB [0, 1]."""
        if cfa == "GBRG":
            rggb_bayer = np.ascontiguousarray(bayer_tile[::-1, :])
        elif cfa == "BGGR":
            rggb_bayer = np.ascontiguousarray(bayer_tile[::-1, ::-1])
        elif cfa == "GRBG":
            rggb_bayer = np.ascontiguousarray(bayer_tile[:, ::-1])
        elif cfa == "RGGB":
            rggb_bayer = np.ascontiguousarray(bayer_tile)
        else:
            raise ValueError(f"Unsupported CFA: {cfa}")

        h, w = rggb_bayer.shape
        rggb = (
            rggb_bayer.reshape(h // 2, 2, w // 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(h // 2, w // 2, 4)
        )
        rggb = np.clip(rggb, 0.0, 1.0)
        h2, w2 = rggb.shape[:2]
        pad_h = (32 - (h2 % 32)) % 32
        pad_w = (32 - (w2 % 32)) % 32
        if pad_h or pad_w:
            rggb = np.pad(rggb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

        iso_arg = float(raw_iso) if raw_iso is not None else float(iso_eff)
        t_rggb = torch.from_numpy(rggb.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
        t_in = self.eld_synth.ksigma_transform(t_rggb, iso=iso_arg, n_eff=n_eff, inverse=False) * self.inp_scale
        t_pred = self.net(t_in) / self.inp_scale
        t_out_lin = self.eld_synth.ksigma_transform(t_pred, iso=iso_arg, n_eff=n_eff, inverse=True)
        out_rgb = np.clip(t_out_lin[0].cpu().numpy().transpose(1, 2, 0)[:h, :w], 0.0, 1.0)

        if cfa == "GBRG":
            return np.ascontiguousarray(out_rgb[::-1, :, :])
        if cfa == "BGGR":
            return np.ascontiguousarray(out_rgb[::-1, ::-1, :])
        if cfa == "GRBG":
            return np.ascontiguousarray(out_rgb[:, ::-1, :])
        return out_rgb


if __name__ == "__main__":
    import sys
    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    skip = BilinearDemosaicSkip().eval()

    # 1. Constant patch test
    r0, g0, b0 = 0.23, 0.51, 0.37
    const_in = torch.zeros(1, 4, 32, 32, dtype=torch.float32)
    const_in[:, 0] = r0
    const_in[:, 1] = g0
    const_in[:, 2] = g0
    const_in[:, 3] = b0
    with torch.no_grad():
        const_out = skip(const_in)[0, :, 2:-2, 2:-2]
    err_const = max(
        float((const_out[0] - r0).abs().max()),
        float((const_out[1] - g0).abs().max()),
        float((const_out[2] - b0).abs().max()),
    )
    print(f"[TEST] Constant BilinearDemosaicSkip max_abs_err = {err_const:.3e}")
    assert err_const < 1e-6, f"Constant error too large: {err_const}"

    # 2. Random Bayer vs OpenCV COLOR_BayerBG2RGB (OpenCV labels RGGB as BG)
    rng = np.random.default_rng(0)
    bayer = rng.integers(0, 65536, size=(64, 64), dtype=np.uint16)
    cv_rgb = cv2.cvtColor(bayer, cv2.COLOR_BayerBG2RGB).astype(np.float32) / 65535.0
    b_f = bayer.astype(np.float32) / 65535.0
    packed = b_f.reshape(32, 2, 32, 2).transpose(0, 2, 1, 3).reshape(32, 32, 4)
    t_packed = torch.from_numpy(packed.transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        ps_rgb = skip(t_packed)[0].numpy().transpose(1, 2, 0)
    err_cv = float(np.abs(ps_rgb[2:-2, 2:-2] - cv_rgb[2:-2, 2:-2]).max())
    print(f"[TEST] Random Bayer vs cv2.COLOR_BayerBG2RGB max_abs_err = {err_cv:.3e}")
    assert err_cv < 1e-5, f"OpenCV parity error too large: {err_cv}"

    # 3. Full JDDNetV1 shape & params
    net = JDDNetV1(head_ch=48, num_head_blocks=4).eval()
    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    x = torch.randn(1, 4, 256, 256)
    with torch.no_grad():
        y = net(x)
    print(f"[OK] JDDNetV1(head_ch=48, head_blocks=4) params={n_total:,} (trainable={n_train:,}) out={tuple(y.shape)}")
    assert tuple(y.shape) == (1, 3, 512, 512)
