"""PyTorch wrapper for MIT mgharbi/demosaicnet (BayerDemosaick joint demosaicking).

NOTE: Released `bayer.pth` assumes GRBG Bayer phase (G r / b G) in WB-applied linear [0, 1].
Converting Meizu 21 GBRG -> GRBG is exact 180-deg flip (`[::-1, ::-1]`, zero border loss).
"""

from __future__ import annotations

import importlib.util
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def _crop_like(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    src_sz = np.array(src.shape)
    tgt_sz = np.array(tgt.shape)
    crop = src_sz[-2:] - tgt_sz[-2:]
    ct = int(crop[0] // 2)
    cb = int(crop[0] - ct)
    cl = int(crop[1] // 2)
    cr = int(crop[1] - cl)
    if ct or cb or cl or cr:
        return src[..., ct : src.shape[-2] - cb, cl : src.shape[-1] - cr]
    return src


class _BayerDemosaickCompat(nn.Module):
    """Exact mirror of mgharbi/demosaicnet BayerDemosaick (avoids legacy pkg_resources dep)."""

    def __init__(self, weights_path: Path, depth: int = 15, width: int = 64, pad: bool = True):
        super().__init__()
        self.depth = depth
        self.width = width
        p = 1 if pad else 0
        layers: OrderedDict[str, nn.Module] = OrderedDict([
            ("pack_mosaic", nn.Conv2d(3, 4, 2, stride=2)),
        ])
        for i in range(depth):
            n_in = 4 if i == 0 else width
            n_out = 2 * width if i == depth - 1 else width
            layers[f"conv{i + 1}"] = nn.Conv2d(n_in, n_out, 3, padding=p)
            layers[f"relu{i + 1}"] = nn.ReLU(inplace=True)
        self.main_processor = nn.Sequential(layers)
        self.residual_predictor = nn.Conv2d(width, 12, 1)
        self.upsampler = nn.ConvTranspose2d(12, 3, 2, stride=2, groups=3)
        self.fullres_processor = nn.Sequential(OrderedDict([
            ("post_conv", nn.Conv2d(6, width, 3, padding=p)),
            ("post_relu", nn.ReLU(inplace=True)),
            ("output", nn.Conv2d(width, 3, 1)),
        ]))
        state = torch.load(str(weights_path), map_location="cpu")
        self.load_state_dict(state, strict=True)

    def forward(self, mosaic: torch.Tensor) -> torch.Tensor:
        features = self.main_processor(mosaic)
        filters = features[:, 0 : self.width]
        masks = features[:, self.width : 2 * self.width]
        residual = self.residual_predictor(filters * masks)
        upsampled = self.upsampler(residual)
        cropped = _crop_like(mosaic, upsampled)
        return self.fullres_processor(torch.cat([cropped, upsampled], dim=1))


class DemosaicNetWrapper:
    def __init__(self, repo_dir: Path, device: torch.device | None = None):
        weights = repo_dir / "demosaicnet" / "data" / "bayer.pth"
        if not weights.exists():
            raise FileNotFoundError(f"DemosaicNet weights not found: {weights}")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = _BayerDemosaickCompat(weights, pad=True).to(self.device)
        self.net.eval()
        self.weights_path = weights

    @torch.no_grad()
    def demosaic_bayer_tile(self, bayer_tile: np.ndarray, wb_gains: tuple[float, float, float], cfa: str = "GBRG") -> np.ndarray:
        """Jointly demosaic an even-sized (H, W) linear Bayer tile -> (H, W, 3) WB-applied linear cam RGB."""
        # Convert to exact GRBG phase (G r / b G)
        if cfa == "GBRG":
            grbg = np.ascontiguousarray(bayer_tile[::-1, ::-1])
        elif cfa == "GRBG":
            grbg = np.ascontiguousarray(bayer_tile)
        elif cfa == "RGGB":
            grbg = np.ascontiguousarray(bayer_tile[:, ::-1])
        elif cfa == "BGGR":
            grbg = np.ascontiguousarray(bayer_tile[::-1, :])
        else:
            raise ValueError(f"Unsupported CFA: {cfa}")

        h, w = grbg.shape
        r_g, g_g, b_g = wb_gains
        # Build sparse 3-ch GRBG mosaic: (0,0)=G, (0,1)=R, (1,0)=B, (1,1)=G
        mosaic = np.zeros((3, h, w), dtype=np.float32)
        mosaic[1, 0::2, 0::2] = np.clip(grbg[0::2, 0::2] * g_g, 0.0, 1.0)
        mosaic[0, 0::2, 1::2] = np.clip(grbg[0::2, 1::2] * r_g, 0.0, 1.0)
        mosaic[2, 1::2, 0::2] = np.clip(grbg[1::2, 0::2] * b_g, 0.0, 1.0)
        mosaic[1, 1::2, 1::2] = np.clip(grbg[1::2, 1::2] * g_g, 0.0, 1.0)

        t_in = torch.from_numpy(mosaic[None]).to(self.device)
        t_out = self.net(t_in)[0].clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
        if cfa == "GBRG":
            return np.ascontiguousarray(t_out[::-1, ::-1])
        if cfa == "RGGB":
            return np.ascontiguousarray(t_out[:, ::-1])
        if cfa == "BGGR":
            return np.ascontiguousarray(t_out[::-1, :])
        return t_out
