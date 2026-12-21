"""Neutral linear-to-sRGB developer & 200% side-by-side ROI comparison grid builder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image, ImageDraw, ImageFont


def linear_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    x = np.clip(rgb_lin, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def develop_dng_neutral(dng_path: Path, exposure_shift: float = 1.0) -> np.ndarray:
    """Neutral reference develop of a DNG via rawpy (consistent WB/no_auto_bright)."""
    alg = getattr(rawpy.DemosaicAlgorithm, "RCD", rawpy.DemosaicAlgorithm.DCB)
    with rawpy.imread(str(dng_path)) as raw:
        rgb16 = raw.postprocess(
            demosaic_algorithm=alg,
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
            bright=exposure_shift,
        )
    return linear_to_srgb_u8(rgb16.astype(np.float32) / 65535.0)


def develop_linear_cam_rgb(rgb_cam_wb: np.ndarray, color_matrix1: np.ndarray, exposure_shift: float = 1.0) -> np.ndarray:
    """Convert WB-applied linear camera RGB (from DemosaicNet) to sRGB uint8 via ColorMatrix1."""
    # XYZ -> cam is color_matrix1, so cam -> XYZ is inv(color_matrix1)
    xyz_to_srgb = np.array(
        [
            [3.2406, -1.5372, -0.4986],
            [-0.9689, 1.8758, 0.0415],
            [0.0557, -0.2040, 1.0570],
        ],
        dtype=np.float32,
    )
    cam_to_xyz = np.linalg.inv(color_matrix1.astype(np.float32))
    mat = xyz_to_srgb @ cam_to_xyz
    # Normalize rows so neutral gray stays neutral
    row_sum = mat.sum(axis=1, keepdims=True)
    mat = mat / np.where(np.abs(row_sum) > 1e-5, row_sum, 1.0)
    rgb = np.clip(rgb_cam_wb @ mat.T, 0.0, 1.0) * exposure_shift
    return linear_to_srgb_u8(rgb)


def pick_interesting_rois(srgb_ref: np.ndarray, patch_size: int = 256) -> list[tuple[str, int, int]]:
    """Pick 2 deterministic ROIs: (1) highest-detail region, (2) darkest textured shadow region."""
    h, w = srgb_ref.shape[:2]
    gray = cv2.cvtColor(srgb_ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    margin = max(64, patch_size // 2)
    step = patch_size // 2
    best_detail = (-1.0, w // 2 - patch_size // 2, h // 2 - patch_size // 2)
    best_shadow = (-1.0, w // 4, h // 2)

    for y in range(margin, h - margin - patch_size, step):
        for x in range(margin, w - margin - patch_size, step):
            g_mean = float(grad[y : y + patch_size, x : x + patch_size].mean())
            l_mean = float(gray[y : y + patch_size, x : x + patch_size].mean())
            if l_mean > 0.12 and l_mean < 0.85 and g_mean > best_detail[0]:
                best_detail = (g_mean, x, y)
            if l_mean > 0.03 and l_mean < 0.25:
                # Favor dark region that still has some structure
                score = (0.28 - l_mean) * 1.0 + g_mean * 3.0
                if score > best_shadow[0]:
                    best_shadow = (score, x, y)

    return [
        ("detail", best_detail[1], best_detail[2]),
        ("shadow", best_shadow[1], best_shadow[2]),
    ]


def save_comparison_grid(
    panels: list[tuple[str, np.ndarray]],
    x0: int,
    y0: int,
    patch_size: int,
    display_scale: int,
    title: str,
    out_path: Path,
    jpeg_quality: int = 88,
) -> None:
    """Save a crisp labeled 200% zoom horizontal/2-row comparison grid."""
    n = len(panels)
    cols = 3 if n >= 5 else n
    rows = (n + cols - 1) // cols
    cell = patch_size * display_scale
    label_h = 34
    title_h = 40
    canvas = Image.new("RGB", (cols * cell, title_h + rows * (cell + label_h)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_label = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    draw.text((14, 10), title, fill=(240, 240, 240), font=font_title)

    for idx, (label, img) in enumerate(panels):
        r, c = divmod(idx, cols)
        px = c * cell
        py = title_h + r * (cell + label_h)
        patch = img[y0 : y0 + patch_size, x0 : x0 + patch_size]
        if display_scale > 1:
            patch = cv2.resize(patch, (cell, cell), interpolation=cv2.INTER_NEAREST)
        canvas.paste(Image.fromarray(patch), (px, py + label_h))
        draw.rectangle([px, py, px + cell, py + label_h], fill=(32, 32, 32))
        draw.text((px + 10, py + 8), label, fill=(255, 220, 120), font=font_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=jpeg_quality, optimize=True)
