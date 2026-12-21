"""Even-coordinate Overlap-Tile inference runner with feather blending & residual mix."""

from __future__ import annotations

from typing import Callable

import numpy as np


def _cosine_blend_window_2d(h: int, w: int, overlap: int) -> np.ndarray:
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if overlap > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap, dtype=np.float32) + 0.5) / overlap)
        ov_h = min(overlap, h // 2)
        ov_w = min(overlap, w // 2)
        wy[:ov_h] = ramp[:ov_h]
        wy[-ov_h:] = ramp[:ov_h][::-1]
        wx[:ov_w] = ramp[:ov_w]
        wx[-ov_w:] = ramp[:ov_w][::-1]
    return np.maximum(wy[:, None] * wx[None, :], 1e-4)


def run_overlap_tiles(
    img: np.ndarray,
    tile_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 512,
    overlap: int = 32,
    out_channels: int | None = None,
) -> np.ndarray:
    """Run tile_fn over img ((H,W) or (H,W,C)) using even-aligned overlapping tiles.

    Guarantees Bayer top-left tile coordinates (y, x) are always multiples of 2.
    """
    is_2d = img.ndim == 2
    h, w = img.shape[:2]
    c_out = out_channels if out_channels is not None else (1 if is_2d else img.shape[2])

    assert tile_size % 2 == 0 and overlap % 2 == 0, "tile_size and overlap must be even for Bayer alignment"
    stride = tile_size - overlap
    assert stride > 0 and stride % 2 == 0, "stride must be positive and even"

    pad_h = (stride - (h - tile_size) % stride) % stride if h > tile_size else (tile_size - h)
    pad_w = (stride - (w - tile_size) % stride) % stride if w > tile_size else (tile_size - w)
    # Keep pad_h/pad_w even
    if pad_h % 2 != 0:
        pad_h += 1
    if pad_w % 2 != 0:
        pad_w += 1

    # Reflect-pad with even offset (0 top, 0 left -> exact Bayer phase preserved!)
    if is_2d:
        padded = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    hp, wp = padded.shape[:2]

    acc = np.zeros((hp, wp, c_out), dtype=np.float32)
    wsum = np.zeros((hp, wp, 1), dtype=np.float32)
    win = _cosine_blend_window_2d(tile_size, tile_size, overlap)[:, :, None]

    ys = list(range(0, hp - tile_size + 1, stride))
    xs = list(range(0, wp - tile_size + 1, stride))
    for y in ys:
        for x in xs:
            assert (y % 2 == 0) and (x % 2 == 0)
            tile_in = padded[y : y + tile_size, x : x + tile_size]
            tile_out = tile_fn(tile_in)
            if tile_out.ndim == 2:
                tile_out = tile_out[:, :, None]
            acc[y : y + tile_size, x : x + tile_size] += tile_out * win
            wsum[y : y + tile_size, x : x + tile_size] += win

    out = (acc / np.maximum(wsum, 1e-6))[:h, :w]
    return out[:, :, 0] if is_2d and out_channels is None else out


def residual_blend(
    merged: np.ndarray,
    denoised: np.ndarray,
    alpha_shadow: float = 0.85,
    alpha_highlight: float = 0.20,
    luma_low: float = 0.04,
    luma_high: float = 0.35,
) -> np.ndarray:
    """Anti-plastic residual detail blending: Final = (1 - a) * merged + a * denoised."""
    if alpha_shadow == alpha_highlight:
        return ((1.0 - alpha_shadow) * merged + alpha_shadow * denoised).astype(np.float32)
    if merged.ndim == 3:
        luma = merged.mean(axis=-1, keepdims=True)
    else:
        luma = merged
    t = np.clip((luma - luma_low) / max(1e-5, luma_high - luma_low), 0.0, 1.0)
    alpha = alpha_shadow + (alpha_highlight - alpha_shadow) * t
    return ((1.0 - alpha) * merged + alpha * denoised).astype(np.float32)
