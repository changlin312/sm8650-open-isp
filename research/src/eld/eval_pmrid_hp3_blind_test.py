#!/usr/bin/env python3
"""Evaluate fine-tuned PMRID_HP3_ELD v1 side-by-side on all 4 real blind-test scenes.

Panels per scene (200% zoom grids):
  1. Single RAW (RCD)
  2. HDR+ Phys (No AI)
  3. HDR+ DemosaicNet
  4. Old PMRID (MegEngine)
  5. PMRID_HP3_ELD v1 (a=1.0)
  6. PMRID_HP3_ELD v1 (adapt a)

Objective metrics:
  - Shadow noise std (Laplacian proxy on G1) & dB reduction vs Single RAW / HDR+ Phys
  - Detail ROI Sobel gradient retention ratio relative to HDR+ Phys (1.00 = identical detail)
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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.demosaicnet_wrapper import DemosaicNetWrapper
from denoisers.pmrid_wrapper import PMRIDDenoiser
from develop import develop_dng_neutral, develop_linear_cam_rgb, pick_interesting_rois, save_comparison_grid
from hdrplus_merge import hdrplus_wiener_merge
from raw_io import load_burst, load_dng_frame, pack_bayer_4ch, unpack_bayer_4ch, write_bayer_dng_like
from run_phase1_blind_test import auto_exposure_gain, measure_flat_noise_std
from tile_runner import residual_blend, run_overlap_tiles


def measure_sobel_energy(srgb_u8: np.ndarray, roi_x: int, roi_y: int, size: int = 256) -> float:
    patch = srgb_u8[roi_y : roi_y + size, roi_x : roi_x + size]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def red_db(val: float, ref: float) -> float:
    if val <= 0.0 or ref <= 0.0:
        return 0.0
    return float(20.0 * np.log10(ref / val))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("research/configs/phase1_default.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("local_data/checkpoints/pmrid_hp3_eld/pmrid_hp3_eld_v1_best.pth"))
    parser.add_argument("--history", type=Path, default=Path("local_data/checkpoints/pmrid_hp3_eld/train_history.json"))
    parser.add_argument("--profile", type=Path, default=Path("manifests/hp3_eld_noise_profile_1.0x.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("local_data/outputs/phase1_eld_v1"))
    parser.add_argument("--crops-dir", type=Path, default=Path("reports/phase1_eld_v1_crops"))
    parser.add_argument("--report", type=Path, default=Path("reports/phase1_eld_v1_blind_test.md"))
    args = parser.parse_args()

    repo_root = args.config.resolve().parents[2]
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = repo_root / cfg["paths"]["raw_datasets_dir"]
    p1_out_dir = repo_root / cfg["paths"]["output_dir"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.crops_dir.mkdir(parents=True, exist_ok=True)

    p1_summary_map: dict[str, dict] = {}
    p1_sum_path = p1_out_dir / "phase1_summary.json"
    if p1_sum_path.exists():
        for r in json.loads(p1_sum_path.read_text(encoding="utf-8")):
            p1_summary_map[str(r["scene"])] = r

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    pmrid_repo = repo_root / cfg["denoisers"]["pmrid"]["repo_dir"]
    pmrid_old = PMRIDDenoiser(pmrid_repo, device=device)
    pmrid_eld = PMRIDDenoiser(pmrid_repo, device=device, ckpt_path=args.ckpt, eld_profile_path=args.profile)
    dnet = DemosaicNetWrapper(repo_root / cfg["denoisers"]["demosaicnet"]["repo_dir"], device=device)
    print(f"[INFO] Old PMRID: {pmrid_old.ckpt_path}")
    print(f"[INFO] ELD PMRID: {pmrid_eld.ckpt_path} + {args.profile}")

    tile_sz = int(cfg["tiling"]["full_tile_size"])
    overlap = int(cfg["tiling"]["full_overlap"])
    a_sh = float(cfg["blending"]["adaptive_alpha_shadow"])
    a_hi = 0.15  # Preserve bright highlights tightly per v1 eval plan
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
        print(f"\n===== SCENE: {name} ({label}) =====")

        frames, metas, _ = load_burst(burst_dir)
        m0 = metas[0]
        cfa = m0.cfa
        single_bayer = frames[0]

        # Reuse Phase 1 HDR+ physical merge if available and matching
        cached_merged = p1_out_dir / name / "02_hdrplus_physical.dng"
        if cached_merged.exists() and name in p1_summary_map:
            merged_bayer, _ = load_dng_frame(cached_merged)
            n_eff = float(p1_summary_map[name]["n_eff"])
            merged_dng = cached_merged
            print(f"[CACHE] Reused {cached_merged} (N_eff={n_eff:.2f})")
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
            merged_dng = sc_out / "02_hdrplus_physical.dng"
            write_bayer_dng_like(m0.path, merged_bayer, merged_dng)
            print(f"[COMPUTED] HDR+ merge (N_eff={n_eff:.2f})")

        single_dng = sc_out / "01_single_frame.dng"
        write_bayer_dng_like(m0.path, single_bayer, single_dng)

        raw_prev_1x = develop_dng_neutral(merged_dng, exposure_shift=1.0)
        exp_gain = auto_exposure_gain(raw_prev_1x, target_median=0.30)

        rgb_single = develop_dng_neutral(single_dng, exposure_shift=exp_gain)
        rgb_merged = develop_dng_neutral(merged_dng, exposure_shift=exp_gain)

        rois = pick_interesting_rois(rgb_merged, patch_size=patch_sz)
        dx, dy = rois[0][1], rois[0][2]
        sx, sy = rois[1][1], rois[1][2]

        # 3. DemosaicNet
        asn = m0.as_shot_neutral
        wb_gains = (float(asn[1] / asn[0]), 1.0, float(asn[1] / asn[2]))
        dnet_lin_rgb = run_overlap_tiles(
            merged_bayer,
            lambda tile: dnet.demosaic_bayer_tile(tile, wb_gains=wb_gains, cfa=cfa),
            tile_size=tile_sz,
            overlap=overlap,
            out_channels=3,
        )
        rgb_dnet = develop_linear_cam_rgb(dnet_lin_rgb, m0.color_matrix1, exposure_shift=exp_gain)

        # 4. Old PMRID (MegEngine pretrained)
        iso_eff = max(50.0, float(m0.iso) / max(1.0, n_eff))
        t0 = time.perf_counter()
        old_bayer = run_overlap_tiles(
            merged_bayer,
            lambda tile: pmrid_old.denoise_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa),
            tile_size=tile_sz,
            overlap=overlap,
        )
        t_old = time.perf_counter() - t0
        old_dng = sc_out / "04_pmrid_old_megengine.dng"
        write_bayer_dng_like(m0.path, old_bayer, old_dng)
        rgb_old = develop_dng_neutral(old_dng, exposure_shift=exp_gain)

        # 5. PMRID_HP3_ELD v1 (alpha=1.0, exact raw_iso + n_eff KSigma)
        t0 = time.perf_counter()
        eld_bayer = run_overlap_tiles(
            merged_bayer,
            lambda tile: pmrid_eld.denoise_bayer_tile(
                tile,
                iso_eff=iso_eff,
                cfa=cfa,
                raw_iso=float(m0.iso),
                n_eff=float(n_eff),
            ),
            tile_size=tile_sz,
            overlap=overlap,
        )
        t_eld = time.perf_counter() - t0
        eld_dng = sc_out / "05_pmrid_hp3_eld_v1_full.dng"
        write_bayer_dng_like(m0.path, eld_bayer, eld_dng)
        rgb_eld_full = develop_dng_neutral(eld_dng, exposure_shift=exp_gain)

        # 6. PMRID_HP3_ELD v1 (luma-adaptive alpha)
        eld_adapt_bayer = residual_blend(merged_bayer, eld_bayer, a_sh, a_hi, l_lo, l_hi)
        eld_adapt_dng = sc_out / "06_pmrid_hp3_eld_v1_adapt.dng"
        write_bayer_dng_like(m0.path, eld_adapt_bayer, eld_adapt_dng)
        rgb_eld_adapt = develop_dng_neutral(eld_adapt_dng, exposure_shift=exp_gain)

        # Metrics
        ns_single = measure_flat_noise_std(single_bayer, sx, sy, patch_sz)
        ns_merged = measure_flat_noise_std(merged_bayer, sx, sy, patch_sz)
        ns_old = measure_flat_noise_std(old_bayer, sx, sy, patch_sz)
        ns_eld = measure_flat_noise_std(eld_bayer, sx, sy, patch_sz)
        ns_eld_a = measure_flat_noise_std(eld_adapt_bayer, sx, sy, patch_sz)

        g_merged = measure_sobel_energy(rgb_merged, dx, dy, patch_sz)
        g_dnet = measure_sobel_energy(rgb_dnet, dx, dy, patch_sz)
        g_old = measure_sobel_energy(rgb_old, dx, dy, patch_sz)
        g_eld = measure_sobel_energy(rgb_eld_full, dx, dy, patch_sz)
        g_eld_a = measure_sobel_energy(rgb_eld_adapt, dx, dy, patch_sz)

        panels = [
            ("1. Single RAW (RCD)", rgb_single),
            (f"2. HDR+ Phys (Neff={n_eff:.1f})", rgb_merged),
            ("3. HDR+ DemosaicNet", rgb_dnet),
            (f"4. Old PMRID (ISOe={iso_eff:.0f})", rgb_old),
            ("5. HP3 ELD v1 (a=1.0)", rgb_eld_full),
            ("6. HP3 ELD v1 (adapt)", rgb_eld_adapt),
        ]

        for roi_kind, rx, ry in rois:
            out_grid = args.crops_dir / f"{name}_{roi_kind}_200pct.jpg"
            save_comparison_grid(
                panels,
                rx,
                ry,
                patch_size=patch_sz,
                display_scale=int(cfg["crops"]["display_scale"]),
                title=f"{label} | ROI: {roi_kind} ({rx},{ry}) | 200% Zoom (HP3 ELD v1)",
                out_path=out_grid,
                jpeg_quality=int(cfg["crops"]["jpeg_quality"]),
            )
            print(f"Saved crop grid: {out_grid.name}")

        row = {
            "scene": name,
            "label": label,
            "iso": int(m0.iso),
            "n_eff": round(n_eff, 2),
            "iso_eff": round(iso_eff, 1),
            "exp_gain": round(exp_gain, 2),
            "t_old_s": round(t_old, 2),
            "t_eld_s": round(t_eld, 2),
            "ns_single": round(ns_single, 6),
            "ns_merged": round(ns_merged, 6),
            "ns_old": round(ns_old, 6),
            "ns_eld_full": round(ns_eld, 6),
            "ns_eld_adapt": round(ns_eld_a, 6),
            "gain_merged_vs_single_db": round(red_db(ns_merged, ns_single), 2),
            "gain_old_vs_single_db": round(red_db(ns_old, ns_single), 2),
            "gain_eld_full_vs_single_db": round(red_db(ns_eld, ns_single), 2),
            "gain_eld_adapt_vs_single_db": round(red_db(ns_eld_a, ns_single), 2),
            "gain_old_vs_merged_db": round(red_db(ns_old, ns_merged), 2),
            "gain_eld_full_vs_merged_db": round(red_db(ns_eld, ns_merged), 2),
            "gain_eld_adapt_vs_merged_db": round(red_db(ns_eld_a, ns_merged), 2),
            "detail_ratio_dnet": round(g_dnet / max(g_merged, 1e-6), 3),
            "detail_ratio_old": round(g_old / max(g_merged, 1e-6), 3),
            "detail_ratio_eld_full": round(g_eld / max(g_merged, 1e-6), 3),
            "detail_ratio_eld_adapt": round(g_eld_a / max(g_merged, 1e-6), 3),
        }
        rows.append(row)
        print(
            f"[METRICS] {name}: shadow vs HDR+ -> Old={row['gain_old_vs_merged_db']:+.2f} dB, "
            f"ELD_full={row['gain_eld_full_vs_merged_db']:+.2f} dB, ELD_adapt={row['gain_eld_adapt_vs_merged_db']:+.2f} dB | "
            f"detail_ratio -> DNet={row['detail_ratio_dnet']:.3f}, Old={row['detail_ratio_old']:.3f}, "
            f"ELD_full={row['detail_ratio_eld_full']:.3f}, ELD_adapt={row['detail_ratio_eld_adapt']:.3f}"
        )

    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Write concise markdown report
    hist = json.loads(args.history.read_text(encoding="utf-8")) if args.history.exists() else None
    lines: list[str] = [
        "# Phase 1 定制 `PMRID_HP3_ELD v1` 盲测报告",
        "",
        "基于三星 HP3 `1.0x` 实测 ELD 物理噪声模型（[`manifests/hp3_eld_noise_profile_1.0x.json`](../manifests/hp3_eld_noise_profile_1.0x.json)）与 7 组 `HDR+` 融合 `gt100` 干净底片（6 训练 + 1 验证，剔除 3 组翻拍屏幕），在本机 RTX 3060 Laptop 6GB 上完成 AMP 轻量微调后，与基线在 4 组真实盲测场景上的横向对比。",
        "",
    ]
    if hist:
        b0 = hist["epoch0_baseline"]
        best = hist["best"]
        lines.extend([
            "## 1. 训练摘要（RTX 3060 Laptop 6GB AMP）",
            "",
            f"- 训练集 / 验证集：`{len(hist['train_files'])}` 组训练 / `{len(hist['val_files'])}` 组验证（剔除 3 组翻拍屏幕）",
            f"- 超参数：`epochs={hist['epochs']}`, `samples/ep={hist['samples_per_epoch']}`, `batch_size={hist['batch_size']}`, `patch={hist['patch_4ch']}×{hist['patch_4ch']} (4ch)`, `lr={hist['lr']}`, `grad_weight={hist['grad_weight']}`",
            f"- 耗时 / 峰值显存：**{hist['total_time_s']} s** / **{hist['peak_vram_mb']} MiB**",
            f"- Epoch 0 基线（官方权重 + HP3 KSigma）：`val_loss = {b0['val_loss']:.6f}`, `val_grad = {b0['val_grad_l1']:.6f}`, `val_psnr = {b0['val_psnr_db']:.2f} dB`",
            f"- 最优 Epoch `{best['epoch']}`：`val_loss = {best['val_loss']:.6f}`, `val_grad = {best['val_grad_l1']:.6f}`, `val_psnr = {best['val_psnr_db']:.2f} dB`（**`{best['val_psnr_db'] - b0['val_psnr_db']:+.2f} dB`**）",
            "",
        ])

    lines.extend([
        "## 2. 4 场景客观指标（暗部降噪增益 + 细节纹理保留率）",
        "",
        "- **暗部降噪增益**（相对 `HDR+ Phys`，越正表示暗部残差越干净）",
        "- **细节保留率**（`detail` ROI Sobel 梯度均值 / `HDR+ Phys`，`1.000` 表示与 `HDR+ Phys` 纹理锐度一致，明显低于 `1.0` 代表涂抹平滑）",
        "",
        "| 场景 | ISO | `N_eff` | `HDR+` vs 单帧 | 旧 PMRID 降噪(vs HDR+) | `ELD v1` 全量降噪(vs HDR+) | `ELD v1` 自适应降噪 | 细节保留: `DNet` | 细节保留: 旧 PMRID | 细节保留: `ELD v1` 全量 | 细节保留: `ELD v1` 自适应 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        lines.append(
            f"| `{r['scene']}` | {r['iso']} | {r['n_eff']:.2f} | {r['gain_merged_vs_single_db']:+.2f} dB | "
            f"{r['gain_old_vs_merged_db']:+.2f} dB | {r['gain_eld_full_vs_merged_db']:+.2f} dB | {r['gain_eld_adapt_vs_merged_db']:+.2f} dB | "
            f"{r['detail_ratio_dnet']:.3f} | {r['detail_ratio_old']:.3f} | **{r['detail_ratio_eld_full']:.3f}** | **{r['detail_ratio_eld_adapt']:.3f}** |"
        )

    lines.extend([
        "",
        "## 3. 200% 局部对比拼图",
        "",
    ])
    for r in rows:
        sc_name = r["scene"]
        lines.append(f"- `{sc_name}`：{r['label']}")
        lines.append(f"  - Detail: [`{sc_name}_detail_200pct.jpg`](phase1_eld_v1_crops/{sc_name}_detail_200pct.jpg)")
        lines.append(f"  - Shadow: [`{sc_name}_shadow_200pct.jpg`](phase1_eld_v1_crops/{sc_name}_shadow_200pct.jpg)")

    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Report written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
