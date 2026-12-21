"""Phase 1 PC Offline Blind-Test Runner for Meizu 21 (SM8650 / HP3).

Compares across all 4 real burst scenes:
  1. Single Frame (frame_00 raw baseline)
  2. HDR+ Physical Merge (8-frame Wiener merge, No AI)
  3. HDR+ + PMRID (full, alpha=1.0, N_eff-scaled ISO)
  4. HDR+ + PMRID (luma-adaptive alpha blending)
  5. HDR+ + DemosaicNet (joint deep demosaicking, WB linear cam RGB)
  6. AGC 9.6 Reference (where paired shot exists)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.demosaicnet_wrapper import DemosaicNetWrapper
from denoisers.pmrid_wrapper import PMRIDDenoiser
from develop import develop_dng_neutral, develop_linear_cam_rgb, pick_interesting_rois, save_comparison_grid
from hdrplus_merge import hdrplus_wiener_merge
from raw_io import load_burst, pack_bayer_4ch, unpack_bayer_4ch, write_bayer_dng_like
from tile_runner import residual_blend, run_overlap_tiles


def measure_flat_noise_std(bayer: np.ndarray, roi_x: int, roi_y: int, size: int = 128) -> float:
    """Estimate high-frequency residual noise std inside a shadow patch via Laplacian proxy."""
    patch = bayer[roi_y : roi_y + size, roi_x : roi_x + size].astype(np.float32)
    # Use 2x2 sub-plane of G1 to avoid Bayer pattern variance
    g1 = patch[0::2, 0::2]
    lap = cv2.Laplacian(g1, cv2.CV_32F, ksize=3)
    return float(np.median(np.abs(lap)) * 1.4826 / np.sqrt(20.0))


def auto_exposure_gain(srgb_u8: np.ndarray, target_median: float = 0.28) -> float:
    gray = srgb_u8.astype(np.float32).mean(axis=-1) / 255.0
    med = float(np.median(gray))
    if med < 1e-3:
        return 1.0
    # Approximate linear gain for comfortable preview brightness (identical across all methods per scene!)
    lin_med = np.power(med, 2.2)
    lin_tgt = np.power(target_median, 2.2)
    return float(np.clip(lin_tgt / max(lin_med, 1e-4), 1.0, 4.0))


def run(cfg_path: Path) -> None:
    repo_root = cfg_path.resolve().parents[2]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    raw_dir = repo_root / cfg["paths"]["raw_datasets_dir"]
    agc_dir = repo_root / cfg["paths"]["agc_reference_dir"]
    out_root = repo_root / cfg["paths"]["output_dir"]
    crops_dir = repo_root / cfg["paths"]["crops_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (cfg["hdrplus"].get("use_cuda", True) and torch.cuda.is_available()) else "cpu")
    print(f"[INFO] Device: {device}")

    pmrid = None
    if cfg["denoisers"]["pmrid"].get("enabled", True):
        try:
            pmrid = PMRIDDenoiser(repo_root / cfg["denoisers"]["pmrid"]["repo_dir"], device=device)
            print(f"[INFO] Loaded PMRID weights: {pmrid.ckpt_path}")
        except Exception as e:
            print(f"[WARN] PMRID unavailable: {e}")

    dnet = None
    if cfg["denoisers"]["demosaicnet"].get("enabled", True):
        try:
            dnet = DemosaicNetWrapper(repo_root / cfg["denoisers"]["demosaicnet"]["repo_dir"], device=device)
            print(f"[INFO] Loaded DemosaicNet weights: {dnet.weights_path}")
        except Exception as e:
            print(f"[WARN] DemosaicNet unavailable: {e}")

    tile_sz = int(cfg["tiling"]["full_tile_size"])
    overlap = int(cfg["tiling"]["full_overlap"])
    a_sh = float(cfg["blending"]["adaptive_alpha_shadow"])
    a_hi = float(cfg["blending"]["adaptive_alpha_highlight"])
    l_lo = float(cfg["blending"]["adaptive_luma_low"])
    l_hi = float(cfg["blending"]["adaptive_luma_high"])

    summary_rows: list[dict[str, object]] = []

    for sc in cfg["scenes"]:
        name = sc["name"]
        folder = sc["folder"]
        label = sc["label"]
        burst_dir = raw_dir / folder
        sc_out = out_root / name
        sc_out.mkdir(parents=True, exist_ok=True)

        print(f"\n===== SCENE: {name} ({label}) =====")
        t0 = time.perf_counter()
        frames, metas, _ = load_burst(burst_dir)
        m0 = metas[0]
        cfa = m0.cfa
        print(f"Loaded {len(frames)} frames | {m0.width}x{m0.height} | CFA={cfa} | ISO={m0.iso}")

        # 1. Single frame baseline DNG
        single_bayer = frames[0]
        single_dng = sc_out / "01_single_frame.dng"
        write_bayer_dng_like(m0.path, single_bayer, single_dng)

        # 2. Pure physical HDR+ Wiener merge
        t_m0 = time.perf_counter()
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
            use_cuda=bool(cfg["hdrplus"].get("use_cuda", True)),
        )
        merged_bayer = unpack_bayer_4ch(merged_4ch, cfa)
        t_merge = time.perf_counter() - t_m0
        merged_dng = sc_out / "02_hdrplus_physical.dng"
        write_bayer_dng_like(m0.path, merged_bayer, merged_dng)
        print(f"HDR+ merge done in {t_merge:.2f}s | empirical N_eff = {n_eff:.2f} / {len(frames)}")

        # Compute consistent neutral preview exposure boost from merged frame
        raw_preview_1x = develop_dng_neutral(merged_dng, exposure_shift=1.0)
        exp_gain = auto_exposure_gain(raw_preview_1x, target_median=0.30)
        print(f"Preview exposure_shift = {exp_gain:.2f}x (applied identically to all open-ISP outputs)")

        rgb_single = develop_dng_neutral(single_dng, exposure_shift=exp_gain)
        rgb_merged = develop_dng_neutral(merged_dng, exposure_shift=exp_gain)
        rois = pick_interesting_rois(rgb_merged, patch_size=int(cfg["crops"]["patch_size"]))
        sx, sy = rois[1][1], rois[1][2]  # shadow ROI

        panels: list[tuple[str, np.ndarray]] = [
            ("1. Single RAW (RCD)", rgb_single),
            (f"2. HDR+ Phys (Neff={n_eff:.1f})", rgb_merged),
        ]

        noise_single = measure_flat_noise_std(single_bayer, sx, sy, int(cfg["crops"]["patch_size"]))
        noise_merged = measure_flat_noise_std(merged_bayer, sx, sy, int(cfg["crops"]["patch_size"]))
        noise_pmrid_full = None
        noise_pmrid_adapt = None
        t_pmrid = 0.0
        t_dnet = 0.0

        # 3 & 4. PMRID (full & luma-adaptive residual blend) with N_eff-scaled ISO (Pitfall #3)
        if pmrid is not None:
            iso_eff = max(50.0, float(m0.iso) / max(1.0, n_eff) * float(cfg["denoisers"]["pmrid"].get("noise_scale_mult", 1.0)))
            t_p0 = time.perf_counter()
            pmrid_bayer = run_overlap_tiles(
                merged_bayer,
                lambda tile: pmrid.denoise_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa),
                tile_size=tile_sz,
                overlap=overlap,
            )
            t_pmrid = time.perf_counter() - t_p0
            pmrid_full_dng = sc_out / "03_hdrplus_pmrid_full.dng"
            write_bayer_dng_like(m0.path, pmrid_bayer, pmrid_full_dng)

            pmrid_adapt_bayer = residual_blend(merged_bayer, pmrid_bayer, a_sh, a_hi, l_lo, l_hi)
            pmrid_adapt_dng = sc_out / "04_hdrplus_pmrid_adaptive.dng"
            write_bayer_dng_like(m0.path, pmrid_adapt_bayer, pmrid_adapt_dng)

            rgb_pmrid_full = develop_dng_neutral(pmrid_full_dng, exposure_shift=exp_gain)
            rgb_pmrid_adapt = develop_dng_neutral(pmrid_adapt_dng, exposure_shift=exp_gain)
            noise_pmrid_full = measure_flat_noise_std(pmrid_bayer, sx, sy, int(cfg["crops"]["patch_size"]))
            noise_pmrid_adapt = measure_flat_noise_std(pmrid_adapt_bayer, sx, sy, int(cfg["crops"]["patch_size"]))
            panels.append((f"3. HDR+ PMRID a=1 (ISOe={iso_eff:.0f})", rgb_pmrid_full))
            panels.append(("4. HDR+ PMRID adapt a", rgb_pmrid_adapt))
            print(f"PMRID done in {t_pmrid:.2f}s (iso_eff={iso_eff:.0f})")

        # 5. DemosaicNet (Joint Demosaicking)
        if dnet is not None:
            asn = m0.as_shot_neutral
            wb_gains = (float(asn[1] / asn[0]), 1.0, float(asn[1] / asn[2]))
            t_d0 = time.perf_counter()
            dnet_lin_rgb = run_overlap_tiles(
                merged_bayer,
                lambda tile: dnet.demosaic_bayer_tile(tile, wb_gains=wb_gains, cfa=cfa),
                tile_size=tile_sz,
                overlap=overlap,
                out_channels=3,
            )
            t_dnet = time.perf_counter() - t_d0
            rgb_dnet = develop_linear_cam_rgb(dnet_lin_rgb, m0.color_matrix1, exposure_shift=exp_gain)
            Image.fromarray(rgb_dnet).save(sc_out / "05_hdrplus_demosaicnet.jpg", quality=92)
            panels.append(("5. HDR+ DemosaicNet", rgb_dnet))
            print(f"DemosaicNet done in {t_dnet:.2f}s")

        # 6. Optional AGC 9.6 JPG reference (separate file note: handheld framing may differ slightly)
        agc_pair = sc.get("agc_pair")
        if agc_pair:
            agc_jpg = agc_dir / f"{agc_pair}.RAW-01.COVER.jpg"
            agc_dng = agc_dir / f"{agc_pair}.RAW-02.ORIGINAL.dng"
            if agc_jpg.exists():
                agc_im = np.array(Image.open(agc_jpg).convert("RGB"))
                if agc_im.shape[:2] == rgb_merged.shape[:2]:
                    panels.append(("6. AGC 9.6 JPG (ref)", agc_im))
            elif agc_dng.exists():
                agc_dev = develop_dng_neutral(agc_dng, exposure_shift=1.0)
                if agc_dev.shape[:2] == rgb_merged.shape[:2]:
                    panels.append(("6. AGC 9.6 DNG (ref)", agc_dev))

        # Save downscaled overview preview of HDR+ + PMRID adaptive
        ov_path = crops_dir / f"{name}_overview.jpg"
        ov_img = panels[3][1] if len(panels) > 3 else rgb_merged
        ov_small = cv2.resize(ov_img, (1000, 750), interpolation=cv2.INTER_AREA)
        Image.fromarray(ov_small).save(ov_path, quality=85, optimize=True)

        # Save labeled 200% zoom crop grids
        for roi_kind, rx, ry in rois:
            out_grid = crops_dir / f"{name}_{roi_kind}_200pct.jpg"
            save_comparison_grid(
                panels,
                rx,
                ry,
                patch_size=int(cfg["crops"]["patch_size"]),
                display_scale=int(cfg["crops"]["display_scale"]),
                title=f"{label}  |  ROI: {roi_kind} ({rx},{ry})  |  200% Nearest-Neighbor",
                out_path=out_grid,
                jpeg_quality=int(cfg["crops"]["jpeg_quality"]),
            )
            print(f"Saved crop grid: {out_grid.name} ({out_grid.stat().st_size // 1024} KB)")

        t_total = time.perf_counter() - t0
        def red_db(val: float | None, ref: float) -> str:
            if val is None or val <= 0 or ref <= 0:
                return "-"
            return f"{20.0 * np.log10(ref / val):+.2f} dB"

        row = {
            "scene": name,
            "label": label,
            "iso": m0.iso,
            "n_eff": round(n_eff, 2),
            "merge_s": round(t_merge, 2),
            "pmrid_s": round(t_pmrid, 2),
            "dnet_s": round(t_dnet, 2),
            "total_s": round(t_total, 2),
            "noise_single": round(noise_single, 5),
            "noise_merged": round(noise_merged, 5),
            "gain_merged_db": red_db(noise_merged, noise_single),
            "gain_pmrid_full_db": red_db(noise_pmrid_full, noise_single),
            "gain_pmrid_adapt_db": red_db(noise_pmrid_adapt, noise_single),
        }
        summary_rows.append(row)
        print(
            f"[SUMMARY] {name}: shadow_std single={noise_single:.5f} -> "
            f"HDR+={noise_merged:.5f} ({row['gain_merged_db']}) | "
            f"PMRID_full={row['gain_pmrid_full_db']} | PMRID_adapt={row['gain_pmrid_adapt_db']}"
        )

    # Save JSON summary inside local_data/outputs/
    import json
    (out_root / "phase1_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print("\n===== PHASE 1 BLIND TEST COMPLETE =====")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("research/configs/phase1_default.yaml"))
    args = parser.parse_args()
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
