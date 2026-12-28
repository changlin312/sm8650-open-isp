#!/usr/bin/env python3
"""True Linear RGB -> HP3 Camera Linear RGB unprocessing & RGGB mosaicing.

Converts clean sRGB PNGs (e.g. DIV2K) into linear camera RGB matching Samsung HP3
(1.0x ColorMatrix1 + random WB/exposure jitter) before RGGB mosaicing and ELD noise.
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch


# Measured Samsung HP3 ColorMatrix1 (XYZ -> cam) from night_cam0_1.0x frame_00.dng
# (can also be overridden at runtime via DNG metadata).
DEFAULT_HP3_CM1 = np.array(
    [
        [1.4922, -0.7109, -0.2266],
        [-0.3672, 1.2422, 0.1484],
        [-0.0859, 0.2109, 0.5938],
    ],
    dtype=np.float32,
)

# Standard sRGB (D65) -> XYZ (D65) matrix
SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)


def srgb_to_linear_np(srgb01: np.ndarray) -> np.ndarray:
    """Exact inverse sRGB EOTF on float32 array in [0, 1]."""
    x = np.clip(srgb01, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def srgb_to_hp3_cam_matrix(cm1: np.ndarray | None = None, jitter: float = 0.0) -> np.ndarray:
    """Return 3x3 row-normalized matrix mapping Linear sRGB -> HP3 Linear Camera RGB (WB-neutral)."""
    m_cm1 = DEFAULT_HP3_CM1 if cm1 is None else cm1.astype(np.float32)
    mat = (m_cm1 @ SRGB_TO_XYZ).astype(np.float32)
    # Row-normalize so neutral D65 gray maps to (1, 1, 1) before WB division
    row_sum = mat.sum(axis=1, keepdims=True)
    mat = mat / np.where(np.abs(row_sum) > 1e-5, row_sum, 1.0)
    if jitter > 0.0:
        j = np.random.uniform(1.0 - jitter, 1.0 + jitter, size=(3, 3)).astype(np.float32)
        mat = mat * j
        row_sum = mat.sum(axis=1, keepdims=True)
        mat = mat / np.where(np.abs(row_sum) > 1e-5, row_sum, 1.0)
    return mat


def unprocess_srgb_to_hp3_cam(
    srgb_u8: np.ndarray,
    cm1: np.ndarray | None = None,
    r_gain_range: Tuple[float, float] = (1.5, 2.6),
    b_gain_range: Tuple[float, float] = (1.3, 2.2),
    exp_range: Tuple[float, float] = (0.25, 1.15),
    matrix_jitter: float = 0.08,
    fixed_params: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Unprocess (H, W, 3) uint8 sRGB -> (3, H, W) float32 HP3 Linear Camera RGB [0, 0.98].

    Returns:
      cam_rgb_chw: (3, H, W) float32 in [0, 0.98]
      wb_gains: (r_gain, 1.0, b_gain) applied as inverse (division)
    """
    lin_srgb = srgb_to_linear_np(srgb_u8.astype(np.float32) / 255.0)
    mat = srgb_to_hp3_cam_matrix(cm1, jitter=(0.0 if fixed_params is not None else matrix_jitter))
    cam = np.einsum("hwc,dc->hwd", lin_srgb, mat).astype(np.float32)
    cam = np.clip(cam, 0.0, 1.0)

    if fixed_params is not None:
        r_gain, b_gain, exp_gain = fixed_params
    else:
        r_gain = random.uniform(*r_gain_range)
        b_gain = random.uniform(*b_gain_range)
        exp_gain = random.uniform(*exp_range)

    # Divide by WB gains (matching real HP3 camera RAW where R ~ 0.5*G, B ~ 0.6*G)
    cam[..., 0] /= max(r_gain, 1e-3)
    cam[..., 2] /= max(b_gain, 1e-3)
    cam *= exp_gain
    cam = np.clip(cam, 0.0, 0.98)
    return np.ascontiguousarray(cam.transpose(2, 0, 1)), (float(r_gain), 1.0, float(b_gain))


def mosaic_rggb_4ch_torch(rgb_chw: torch.Tensor) -> torch.Tensor:
    """Exact RGGB mosaic from (B, 3, H, W) Linear RGB -> (B, 4, H/2, W/2) [R, Gr, Gb, B]."""
    r = rgb_chw[:, 0:1, 0::2, 0::2]
    gr = rgb_chw[:, 1:2, 0::2, 1::2]
    gb = rgb_chw[:, 1:2, 1::2, 0::2]
    b = rgb_chw[:, 2:3, 1::2, 1::2]
    return torch.cat([r, gr, gb, b], dim=1)


def mosaic_rggb_bayer_np(rgb_hwc: np.ndarray) -> np.ndarray:
    """Exact RGGB mosaic from (H, W, 3) -> (H, W) Bayer."""
    h, w, _ = rgb_hwc.shape
    out = np.empty((h, w), dtype=rgb_hwc.dtype)
    out[0::2, 0::2] = rgb_hwc[0::2, 0::2, 0]
    out[0::2, 1::2] = rgb_hwc[0::2, 1::2, 1]
    out[1::2, 0::2] = rgb_hwc[1::2, 0::2, 1]
    out[1::2, 1::2] = rgb_hwc[1::2, 1::2, 2]
    return out


def load_hp3_color_matrix1() -> np.ndarray:
    """Load measured HP3 ColorMatrix1 from night_cam0_1.0x frame_00.dng if present."""
    from pathlib import Path
    import sys

    src_dir = str(Path(__file__).resolve().parents[1])
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from raw_io import load_dng_frame

    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "local_data" / "raw_datasets" / "night_cam0_1.0x_20261221_152055" / "frame_00.dng"
    if cand.exists():
        _, meta = load_dng_frame(cand)
        return meta.color_matrix1.astype(np.float32)
    return DEFAULT_HP3_CM1.copy()
