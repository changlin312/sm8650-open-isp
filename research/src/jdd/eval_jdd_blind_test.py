#!/usr/bin/env python3
"""Evaluate JDD-HP3-v1 vs PMRID-HP3-v2 + RCD on 4 real HP3 blind-test scenes.

Panels per scene (200% zoom grids in reports/jdd_v1_crops/):
  1. Single RAW + RCD
  2. HDR+ Phys + RCD
  3. PMRID-v2 + RCD (a=1.0)
  4. PMRID-v2 + RCD (adapt)
  5. JDD-v1 (a=1.0)
  6. JDD-v1 (adapt)

Apples-to-apples development:
  All 6 methods produce Linear Camera RGB (H, W, 3) in [0, 1] and pass through
  the exact same cam_rgb_to_srgb() function (WB + ColorMatrix1 + exposure_shift).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.jdd_v1 import JDDv1Denoiser
from develop import linear_to_srgb_u8, pick_interesting_rois, save_comparison_grid
from eld.eval_pmrid_v2_blind_test import PMRIDv2Denoiser, measure_sobel_energy, red_db
from hdrplus_merge import hdrplus_wiener_merge
from jdd.rcd_ref import rcd_demosaic_bayer_np
from raw_io import load_burst, load_dng_frame, pack_bayer_4ch, unpack_bayer_4ch, write_bayer_dng_like
from run_phase1_blind_test import auto_exposure_gain
from tile_runner import residual_blend, run_overlap_tiles


XYZ_TO_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ],
    dtype=np.float32,
)


def cam_rgb_to_srgb_u8(
    rgb_cam_lin: np.ndarray,
    as_shot_neutral: list[float],
    color_matrix1: np.ndarray,
    exposure_shift: float = 1.0,
) -> np.ndarray:
    """Convert raw-WB Linear Camera RGB [0, 1] -> sRGB uint8 via neutral ColorMatrix1."""
    wb = np.array([1.0 / max(x, 1e-6) for x in as_shot_neutral], dtype=np.float32)
    wb = wb / max(wb[1], 1e-6)
    rgb_wb = np.clip(rgb_cam_lin * wb.reshape(1, 1, 3), 0.0, 1.0)
    cam_to_xyz = np.linalg.inv(color_matrix1.astype(np.float32))
    mat = XYZ_TO_SRGB @ cam_to_xyz
    row_sum = mat.sum(axis=1, keepdims=True)
    mat = mat / np.where(np.abs(row_sum) > 1e-5, row_sum, 1.0)
    srgb_lin = np.clip(rgb_wb @ mat.T, 0.0, 1.0) * exposure_shift
    return linear_to_srgb_u8(srgb_lin)


def measure_shadow_noise_g_lap(rgb_lin: np.ndarray, roi_x: int, roi_y: int, size: int = 256) -> float:
    """Robust Laplacian MAD noise std proxy on linear G channel inside shadow ROI."""
    patch = rgb_lin[roi_y : roi_y + size, roi_x : roi_x + size, 1].astype(np.float32)
    lap = cv2.Laplacian(patch, cv2.CV_32F, ksize=3)
    return float(np.median(np.abs(lap)) / 0.6745)


def measure_shadow_color_cast_dn_rgb(
    pred_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    roi_x: int,
    roi_y: int,
    size: int = 256,
    scale_dn: float = 959.0,
) -> tuple[float, float]:
    p = pred_rgb[roi_y : roi_y + size, roi_x : roi_x + size]
    r = ref_rgb[roi_y : roi_y + size, roi_x : roi_x + size]
    d_rg = float(np.mean((p[..., 0] - p[..., 1]) - (r[..., 0] - r[..., 1])) * scale_dn)
    d_bg = float(np.mean((p[..., 2] - p[..., 1]) - (r[..., 2] - r[..., 1])) * scale_dn)
    return d_rg, d_bg


def measure_hf_false_color(
    rgb_cam_lin: np.ndarray,
    as_shot_neutral: list[float],
    roi_x: int,
    roi_y: int,
    size: int = 256,
) -> tuple[float, float]:
    """High-frequency false-color/zipper proxy: std(Laplacian(R_wb - G)), std(Laplacian(B_wb - G))."""
    wb = np.array([1.0 / max(x, 1e-6) for x in as_shot_neutral], dtype=np.float32)
    wb = wb / max(wb[1], 1e-6)
    p = rgb_cam_lin[roi_y : roi_y + size, roi_x : roi_x + size]
    rg = (p[..., 0] * wb[0] - p[..., 1]).astype(np.float32)
    bg = (p[..., 2] * wb[2] - p[..., 1]).astype(np.float32)
    l_rg = cv2.Laplacian(rg, cv2.CV_32F, ksize=3)
    l_bg = cv2.Laplacian(bg, cv2.CV_32F, ksize=3)
    return float(np.std(l_rg)), float(np.std(l_bg))


def blend_rgb_adaptive(
    ref_rgb: np.ndarray,
    jdd_rgb: np.ndarray,
    merged_bayer: np.ndarray,
    alpha_shadow: float = 0.85,
    alpha_highlight: float = 0.15,
    luma_low: float = 0.04,
    luma_high: float = 0.35,
) -> np.ndarray:
    """Adaptive residual blend in Linear Camera RGB matching tile_runner.residual_blend."""
    h, w = merged_bayer.shape
    luma_q = merged_bayer.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    luma_full = np.repeat(np.repeat(luma_q, 2, axis=0), 2, axis=1)[..., None]
    t = np.clip((luma_full - luma_low) / max(1e-5, luma_high - luma_low), 0.0, 1.0)
    alpha = (alpha_shadow + (alpha_highlight - alpha_shadow) * t).astype(np.float32)
    return ((1.0 - alpha) * ref_rgb + alpha * jdd_rgb).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "research" / "configs" / "phase1_default.yaml")
    parser.add_argument("--v2-ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_v2" / "pmrid_hp3_v2_best.pth")
    parser.add_argument("--jdd-v1-ckpt", type=Path, default=None, help="Optional JDD-v1 checkpoint for 3-way comparison")
    parser.add_argument("--jdd-ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "jdd_hp3_v1" / "jdd_hp3_v1_best.pth")
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "outputs" / "jdd_v1_blind_test")
    parser.add_argument("--crops-dir", type=Path, default=REPO_ROOT / "reports" / "jdd_v1_crops")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = REPO_ROOT / cfg["paths"]["raw_datasets_dir"]
    p1_out_dir = REPO_ROOT / cfg["paths"]["output_dir"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.crops_dir.mkdir(parents=True, exist_ok=True)

    p1_summary_map: dict[str, dict] = {}
    p1_sum_path = p1_out_dir / "phase1_summary.json"
    if p1_sum_path.exists():
        for r in json.loads(p1_sum_path.read_text(encoding="utf-8")):
            p1_summary_map[str(r["scene"])] = r

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v2_model = PMRIDv2Denoiser(ckpt_path=args.v2_ckpt, eld_profile_path=args.profile, device=device)
    jdd_v1_model = (
        JDDv1Denoiser(ckpt_path=args.jdd_v1_ckpt, eld_profile_path=args.profile, device=device)
        if (args.jdd_v1_ckpt is not None and args.jdd_v1_ckpt.exists())
        else None
    )
    jdd_model = JDDv1Denoiser(ckpt_path=args.jdd_ckpt, eld_profile_path=args.profile, device=device)
    scale_dn = float(jdd_model.eld_synth.scale_dn)
    print(f"[INFO] Device={device} | v2={args.v2_ckpt.name} | jdd_v1={args.jdd_v1_ckpt.name if jdd_v1_model else 'None'} | jdd={args.jdd_ckpt.name}", flush=True)

    tile_sz = int(cfg["tiling"]["full_tile_size"])
    overlap = int(cfg["tiling"]["full_overlap"])
    a_sh = float(cfg["blending"]["adaptive_alpha_shadow"])
    a_hi = 0.15
    l_lo = float(cfg["blending"]["adaptive_luma_low"])
    l_hi = float(cfg["blending"]["adaptive_luma_high"])
    patch_sz = int(cfg["crops"]["patch_size"])

    rows: list[dict[str, object]] = []
    for sc in cfg["scenes"]:
        name = sc["name"]
        folder = sc["folder"]
        label = sc["label"]
        burst_dir = raw_dir / folder
        sc_out = args.out_dir / name
        sc_out.mkdir(parents=True, exist_ok=True)
        print(f"\n===== SCENE: {name} ({label}) =====", flush=True)

        frames, metas, _ = load_burst(burst_dir)
        m0 = metas[0]
        cfa = m0.cfa
        single_bayer = frames[0]

        cached_merged = p1_out_dir / name / "02_hdrplus_physical.dng"
        if cached_merged.exists() and name in p1_summary_map:
            merged_bayer, _ = load_dng_frame(cached_merged)
            n_eff = float(p1_summary_map[name]["n_eff"])
            print(f"[CACHE] Reused {cached_merged} (N_eff={n_eff:.2f})", flush=True)
        else:
            frames_4ch = [pack_bayer_4ch(f, cfa) for f in frames]
            merged_4ch, n_eff = hdrplus_wiener_merge(
                frames_4ch,
                m0.noise_profile,
                white_minus_black=m0.white_level - float(np.mean(m0.black_level)),
                tile_size=int(cfg["hdrplus"]["tile_size_4ch"]),
                tile_stride=int(cfg["hdrplus"]["tile_stride_4ch"]),
                pyramid_levels=int(cfg["hdrplus"]["pyramid_levels"]),
                search_radius=int(cfg["hdrplus"]["search_radius"]),
                wiener_c=float(cfg["hdrplus"]["wiener_c"]),
                use_cuda=True,
            )
            merged_bayer = unpack_bayer_4ch(merged_4ch, cfa)

        iso_eff = max(50.0, float(m0.iso) / max(1.0, n_eff))
        wb_raw = [1.0 / max(x, 1e-6) for x in m0.as_shot_neutral]
        wb_gains = (wb_raw[0] / wb_raw[1], 1.0, wb_raw[2] / wb_raw[1])

        # 1-2. Single RAW + RCD and HDR+ Phys + RCD (WB-pre-scaled matching engine rcd_demosaic.cpp)
        lin_single = rcd_demosaic_bayer_np(single_bayer, cfa=cfa, wb_gains=wb_gains)
        lin_merged = rcd_demosaic_bayer_np(merged_bayer, cfa=cfa, wb_gains=wb_gains)

        # 3-4. PMRID-HP3-v2 + RCD (full & adapt)
        t0 = time.perf_counter()
        v2_bayer = run_overlap_tiles(
            merged_bayer,
            lambda tile: v2_model.denoise_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa, raw_iso=float(m0.iso), n_eff=float(n_eff)),
            tile_size=tile_sz,
            overlap=overlap,
        )
        t_v2 = time.perf_counter() - t0
        v2_adapt_bayer = residual_blend(merged_bayer, v2_bayer, a_sh, a_hi, l_lo, l_hi)
        lin_v2_f = rcd_demosaic_bayer_np(v2_bayer, cfa=cfa, wb_gains=wb_gains)
        lin_v2_a = rcd_demosaic_bayer_np(v2_adapt_bayer, cfa=cfa, wb_gains=wb_gains)

        # 5-6. JDD (primary, e.g. v2) + optional JDD-v1
        lin_jdd_v1_f = None
        if jdd_v1_model is not None:
            lin_jdd_v1_f = run_overlap_tiles(
                merged_bayer,
                lambda tile: jdd_v1_model.denoise_demosaic_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa, raw_iso=float(m0.iso), n_eff=float(n_eff)),
                tile_size=tile_sz,
                overlap=overlap,
                out_channels=3,
            )
        t0 = time.perf_counter()
        lin_jdd_f = run_overlap_tiles(
            merged_bayer,
            lambda tile: jdd_model.denoise_demosaic_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa, raw_iso=float(m0.iso), n_eff=float(n_eff)),
            tile_size=tile_sz,
            overlap=overlap,
            out_channels=3,
        )
        t_jdd = time.perf_counter() - t0
        lin_jdd_a = blend_rgb_adaptive(lin_merged, lin_jdd_f, merged_bayer, a_sh, a_hi, l_lo, l_hi)

        # Auto exposure gain matched on HDR+ Phys linear camera RGB -> sRGB
        prev_1x = cam_rgb_to_srgb_u8(lin_merged, m0.as_shot_neutral, m0.color_matrix1, exposure_shift=1.0)
        exp_gain = auto_exposure_gain(prev_1x, target_median=0.30)

        srgb_single = cam_rgb_to_srgb_u8(lin_single, m0.as_shot_neutral, m0.color_matrix1, exp_gain)
        srgb_merged = cam_rgb_to_srgb_u8(lin_merged, m0.as_shot_neutral, m0.color_matrix1, exp_gain)
        srgb_v2_f = cam_rgb_to_srgb_u8(lin_v2_f, m0.as_shot_neutral, m0.color_matrix1, exp_gain)
        srgb_v2_a = cam_rgb_to_srgb_u8(lin_v2_a, m0.as_shot_neutral, m0.color_matrix1, exp_gain)
        srgb_jdd_v1_f = cam_rgb_to_srgb_u8(lin_jdd_v1_f, m0.as_shot_neutral, m0.color_matrix1, exp_gain) if lin_jdd_v1_f is not None else None
        srgb_jdd_f = cam_rgb_to_srgb_u8(lin_jdd_f, m0.as_shot_neutral, m0.color_matrix1, exp_gain)
        srgb_jdd_a = cam_rgb_to_srgb_u8(lin_jdd_a, m0.as_shot_neutral, m0.color_matrix1, exp_gain)

        rois = pick_interesting_rois(srgb_merged, patch_size=patch_sz)
        dx, dy = rois[0][1], rois[0][2]
        sx, sy = rois[1][1], rois[1][2]

        # Objective metrics
        ns_single = measure_shadow_noise_g_lap(lin_single, sx, sy, patch_sz)
        ns_merged = measure_shadow_noise_g_lap(lin_merged, sx, sy, patch_sz)
        ns_v2_f = measure_shadow_noise_g_lap(lin_v2_f, sx, sy, patch_sz)
        ns_v2_a = measure_shadow_noise_g_lap(lin_v2_a, sx, sy, patch_sz)
        ns_jdd_f = measure_shadow_noise_g_lap(lin_jdd_f, sx, sy, patch_sz)
        ns_jdd_a = measure_shadow_noise_g_lap(lin_jdd_a, sx, sy, patch_sz)

        g_merged = measure_sobel_energy(srgb_merged, dx, dy, patch_sz)
        g_v2_f = measure_sobel_energy(srgb_v2_f, dx, dy, patch_sz)
        g_v2_a = measure_sobel_energy(srgb_v2_a, dx, dy, patch_sz)
        g_jdd_f = measure_sobel_energy(srgb_jdd_f, dx, dy, patch_sz)
        g_jdd_a = measure_sobel_energy(srgb_jdd_a, dx, dy, patch_sz)

        v2_rg, v2_bg = measure_shadow_color_cast_dn_rgb(lin_v2_f, lin_merged, sx, sy, patch_sz, scale_dn)
        jdd_rg, jdd_bg = measure_shadow_color_cast_dn_rgb(lin_jdd_f, lin_merged, sx, sy, patch_sz, scale_dn)
        jdda_rg, jdda_bg = measure_shadow_color_cast_dn_rgb(lin_jdd_a, lin_merged, sx, sy, patch_sz, scale_dn)

        fc_m_rg, fc_m_bg = measure_hf_false_color(lin_merged, m0.as_shot_neutral, dx, dy, patch_sz)
        fc_v2_rg, fc_v2_bg = measure_hf_false_color(lin_v2_f, m0.as_shot_neutral, dx, dy, patch_sz)
        fc_jdd_rg, fc_jdd_bg = measure_hf_false_color(lin_jdd_f, m0.as_shot_neutral, dx, dy, patch_sz)

        if srgb_jdd_v1_f is not None:
            panels = [
                (f"1. HDR+ Phys + RCD (N={n_eff:.1f})", srgb_merged),
                ("2. PMRID-v2 + RCD (a=1.0)", srgb_v2_f),
                ("3. JDD-v1 (a=1.0)", srgb_jdd_v1_f),
                ("4. JDD-v2 (a=1.0)", srgb_jdd_f),
                ("5. JDD-v2 (adapt)", srgb_jdd_a),
                ("6. PMRID-v2 + RCD (adapt)", srgb_v2_a),
            ]
        else:
            panels = [
                ("1. Single RAW + RCD", srgb_single),
                (f"2. HDR+ Phys + RCD (N={n_eff:.1f})", srgb_merged),
                ("3. PMRID-v2 + RCD (a=1.0)", srgb_v2_f),
                ("4. PMRID-v2 + RCD (adapt)", srgb_v2_a),
                ("5. JDD-v1 (a=1.0)", srgb_jdd_f),
                ("6. JDD-v1 (adapt)", srgb_jdd_a),
            ]
        for roi_kind, rx, ry in rois:
            out_grid = args.crops_dir / f"{name}_{roi_kind}_200pct.jpg"
            save_comparison_grid(
                panels,
                rx,
                ry,
                patch_size=patch_sz,
                display_scale=int(cfg["crops"]["display_scale"]),
                title=f"{label} | ROI: {roi_kind} ({rx},{ry}) | 200% Zoom (PMRID-v2+RCD vs JDD-v1)",
                out_path=out_grid,
                jpeg_quality=int(cfg["crops"]["jpeg_quality"]),
            )
            print(f"Saved crop grid: {out_grid.name}", flush=True)

        row = {
            "scene": name,
            "label": label,
            "iso": int(m0.iso),
            "n_eff": round(n_eff, 2),
            "exp_gain": round(exp_gain, 2),
            "t_v2_s": round(t_v2, 2),
            "t_jdd_s": round(t_jdd, 2),
            "gain_merged_vs_single_db": round(red_db(ns_merged, ns_single), 2),
            "gain_v2_full_vs_merged_db": round(red_db(ns_v2_f, ns_merged), 2),
            "gain_v2_adapt_vs_merged_db": round(red_db(ns_v2_a, ns_merged), 2),
            "gain_jdd_full_vs_merged_db": round(red_db(ns_jdd_f, ns_merged), 2),
            "gain_jdd_adapt_vs_merged_db": round(red_db(ns_jdd_a, ns_merged), 2),
            "detail_ratio_v2_full": round(g_v2_f / max(g_merged, 1e-6), 3),
            "detail_ratio_v2_adapt": round(g_v2_a / max(g_merged, 1e-6), 3),
            "detail_ratio_jdd_full": round(g_jdd_f / max(g_merged, 1e-6), 3),
            "detail_ratio_jdd_adapt": round(g_jdd_a / max(g_merged, 1e-6), 3),
            "shadow_cast_v2_full_rg_dn": round(v2_rg, 4),
            "shadow_cast_v2_full_bg_dn": round(v2_bg, 4),
            "shadow_cast_jdd_full_rg_dn": round(jdd_rg, 4),
            "shadow_cast_jdd_full_bg_dn": round(jdd_bg, 4),
            "shadow_cast_jdd_adapt_rg_dn": round(jdda_rg, 4),
            "shadow_cast_jdd_adapt_bg_dn": round(jdda_bg, 4),
            "hf_fc_merged_rg": round(fc_m_rg, 5),
            "hf_fc_merged_bg": round(fc_m_bg, 5),
            "hf_fc_v2_rg": round(fc_v2_rg, 5),
            "hf_fc_v2_bg": round(fc_v2_bg, 5),
            "hf_fc_jdd_rg": round(fc_jdd_rg, 5),
            "hf_fc_jdd_bg": round(fc_jdd_bg, 5),
        }
        rows.append(row)
        print(
            f"[METRICS] {name}: shadow vs HDR+RCD -> "
            f"v2_f={row['gain_v2_full_vs_merged_db']:+.2f} dB, jdd_f={row['gain_jdd_full_vs_merged_db']:+.2f} dB, "
            f"jdd_a={row['gain_jdd_adapt_vs_merged_db']:+.2f} dB | "
            f"detail -> v2_f={row['detail_ratio_v2_full']:.3f}, jdd_f={row['detail_ratio_jdd_full']:.3f}, "
            f"jdd_a={row['detail_ratio_jdd_adapt']:.3f} | "
            f"cast_jdd_f=(RG:{jdd_rg:+.4f}, BG:{jdd_bg:+.4f}) DN | "
            f"fc_lap(RG/BG): v2={fc_v2_rg:.5f}/{fc_v2_bg:.5f} jdd={fc_jdd_rg:.5f}/{fc_jdd_bg:.5f}",
            flush=True,
        )

    sum_path = args.out_dir / "summary.json"
    sum_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved JDD blind-test summary: {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
