#!/usr/bin/env python3
"""Evaluate distilled PMRID-HP3-v2 vs PMRID_HP3_ELD_v1 on 4 real blind-test scenes.

Panels per scene (200% zoom grids):
  1. Single RAW (RCD)
  2. HDR+ Phys (No AI)
  3. PMRID_HP3_ELD v1 (a=1.0)
  4. PMRID_HP3_ELD v1 (adapt)
  5. PMRID-HP3-v2 (a=1.0)
  6. PMRID-HP3-v2 (adapt)

Objective metrics:
  - Shadow noise std (Laplacian proxy on G1) & dB reduction vs Single RAW / HDR+ Phys
  - Detail ROI Sobel gradient retention ratio vs HDR+ Phys (gate: >= 0.96)
  - Shadow color cast (R-G and B-G mean deviation in DN vs HDR+ Phys, gate: < 0.15 DN)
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

from denoisers.pmrid_v2 import PMRIDv2Network
from denoisers.pmrid_wrapper import PMRIDDenoiser
from develop import develop_dng_neutral, pick_interesting_rois, save_comparison_grid
from eld.noise_synth import HP3ELDNoiseSynthesizer
from hdrplus_merge import hdrplus_wiener_merge
from raw_io import load_burst, load_dng_frame, pack_bayer_4ch, unpack_bayer_4ch, write_bayer_dng_like
from run_phase1_blind_test import auto_exposure_gain, measure_flat_noise_std
from tile_runner import residual_blend, run_overlap_tiles


class PMRIDv2Denoiser:
    """Thin inference wrapper matching PMRIDDenoiser.denoise_bayer_tile contract."""

    def __init__(
        self,
        ckpt_path: Path,
        eld_profile_path: Path,
        device: torch.device | None = None,
        inp_scale: float = 256.0,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = PMRIDv2Network().to(self.device)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        state = ckpt["state_dict"] if (isinstance(ckpt, dict) and "state_dict" in ckpt) else ckpt
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.eld_synth = HP3ELDNoiseSynthesizer.from_json(eld_profile_path)
        self.inp_scale = inp_scale
        self.ckpt_path = ckpt_path

    @torch.no_grad()
    def denoise_bayer_tile(
        self,
        bayer_tile: np.ndarray,
        iso_eff: float,
        cfa: str = "GBRG",
        raw_iso: float | None = None,
        n_eff: float = 1.0,
    ) -> np.ndarray:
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
        out_rggb = np.clip(t_out_lin[0].cpu().numpy().transpose(1, 2, 0)[:h2, :w2], 0.0, 1.0)

        out_bayer = (
            out_rggb.reshape(h2, w2, 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(h, w)
        )
        if cfa == "GBRG":
            return np.ascontiguousarray(out_bayer[::-1, :])
        if cfa == "BGGR":
            return np.ascontiguousarray(out_bayer[::-1, ::-1])
        if cfa == "GRBG":
            return np.ascontiguousarray(out_bayer[:, ::-1])
        return out_bayer


def measure_sobel_energy(srgb_u8: np.ndarray, roi_x: int, roi_y: int, size: int = 256) -> float:
    patch = srgb_u8[roi_y : roi_y + size, roi_x : roi_x + size]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def measure_shadow_color_cast_dn(
    pred_bayer: np.ndarray,
    ref_bayer: np.ndarray,
    cfa: str,
    roi_x: int,
    roi_y: int,
    size: int = 256,
    scale_dn: float = 959.0,
) -> tuple[float, float]:
    """Return (delta_R_minus_G_DN, delta_B_minus_G_DN) in the even-aligned shadow ROI."""
    x0 = roi_x & ~1
    y0 = roi_y & ~1
    sz = size & ~1
    p_roi = pack_bayer_4ch(pred_bayer[y0 : y0 + sz, x0 : x0 + sz], cfa)
    r_roi = pack_bayer_4ch(ref_bayer[y0 : y0 + sz, x0 : x0 + sz], cfa)
    gp = 0.5 * (p_roi[..., 1] + p_roi[..., 2])
    gr = 0.5 * (r_roi[..., 1] + r_roi[..., 2])
    d_rg = float(np.mean((p_roi[..., 0] - gp) - (r_roi[..., 0] - gr)) * scale_dn)
    d_bg = float(np.mean((p_roi[..., 3] - gp) - (r_roi[..., 3] - gr)) * scale_dn)
    return d_rg, d_bg


def red_db(val: float, ref: float) -> float:
    if val <= 0.0 or ref <= 0.0:
        return 0.0
    return float(20.0 * np.log10(ref / val))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "research" / "configs" / "phase1_default.yaml")
    parser.add_argument("--v1-ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_eld" / "pmrid_hp3_eld_v1_best.pth")
    parser.add_argument("--v2-ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_v2" / "pmrid_hp3_v2_best.pth")
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "outputs" / "pmrid_v2_blind_test")
    parser.add_argument("--crops-dir", type=Path, default=REPO_ROOT / "reports" / "pmrid_v2_crops")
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
    pmrid_repo = REPO_ROOT / cfg["denoisers"]["pmrid"]["repo_dir"]
    v1_model = PMRIDDenoiser(pmrid_repo, device=device, ckpt_path=args.v1_ckpt, eld_profile_path=args.profile)
    v2_model = PMRIDv2Denoiser(ckpt_path=args.v2_ckpt, eld_profile_path=args.profile, device=device)
    scale_dn = float(v2_model.eld_synth.scale_dn)
    print(f"[INFO] Device={device} | v1={args.v1_ckpt.name} | v2={args.v2_ckpt.name}")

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
        print(f"\n===== SCENE: {name} ({label}) =====")

        frames, metas, _ = load_burst(burst_dir)
        m0 = metas[0]
        cfa = m0.cfa
        single_bayer = frames[0]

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

        single_dng = sc_out / "01_single_frame.dng"
        write_bayer_dng_like(m0.path, single_bayer, single_dng)
        raw_prev_1x = develop_dng_neutral(merged_dng, exposure_shift=1.0)
        exp_gain = auto_exposure_gain(raw_prev_1x, target_median=0.30)

        rgb_single = develop_dng_neutral(single_dng, exposure_shift=exp_gain)
        rgb_merged = develop_dng_neutral(merged_dng, exposure_shift=exp_gain)

        rois = pick_interesting_rois(rgb_merged, patch_size=patch_sz)
        dx, dy = rois[0][1], rois[0][2]
        sx, sy = rois[1][1], rois[1][2]
        iso_eff = max(50.0, float(m0.iso) / max(1.0, n_eff))

        # v1 full & adapt
        t0 = time.perf_counter()
        v1_bayer = run_overlap_tiles(
            merged_bayer,
            lambda tile: v1_model.denoise_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa, raw_iso=float(m0.iso), n_eff=float(n_eff)),
            tile_size=tile_sz,
            overlap=overlap,
        )
        t_v1 = time.perf_counter() - t0
        v1_adapt = residual_blend(merged_bayer, v1_bayer, a_sh, a_hi, l_lo, l_hi)

        # v2 full & adapt
        t0 = time.perf_counter()
        v2_bayer = run_overlap_tiles(
            merged_bayer,
            lambda tile: v2_model.denoise_bayer_tile(tile, iso_eff=iso_eff, cfa=cfa, raw_iso=float(m0.iso), n_eff=float(n_eff)),
            tile_size=tile_sz,
            overlap=overlap,
        )
        t_v2 = time.perf_counter() - t0
        v2_adapt = residual_blend(merged_bayer, v2_bayer, a_sh, a_hi, l_lo, l_hi)

        dng_v1_f = sc_out / "03_pmrid_v1_full.dng"
        dng_v1_a = sc_out / "04_pmrid_v1_adapt.dng"
        dng_v2_f = sc_out / "05_pmrid_v2_full.dng"
        dng_v2_a = sc_out / "06_pmrid_v2_adapt.dng"
        write_bayer_dng_like(m0.path, v1_bayer, dng_v1_f)
        write_bayer_dng_like(m0.path, v1_adapt, dng_v1_a)
        write_bayer_dng_like(m0.path, v2_bayer, dng_v2_f)
        write_bayer_dng_like(m0.path, v2_adapt, dng_v2_a)

        rgb_v1_f = develop_dng_neutral(dng_v1_f, exposure_shift=exp_gain)
        rgb_v1_a = develop_dng_neutral(dng_v1_a, exposure_shift=exp_gain)
        rgb_v2_f = develop_dng_neutral(dng_v2_f, exposure_shift=exp_gain)
        rgb_v2_a = develop_dng_neutral(dng_v2_a, exposure_shift=exp_gain)

        ns_single = measure_flat_noise_std(single_bayer, sx, sy, patch_sz)
        ns_merged = measure_flat_noise_std(merged_bayer, sx, sy, patch_sz)
        ns_v1_f = measure_flat_noise_std(v1_bayer, sx, sy, patch_sz)
        ns_v1_a = measure_flat_noise_std(v1_adapt, sx, sy, patch_sz)
        ns_v2_f = measure_flat_noise_std(v2_bayer, sx, sy, patch_sz)
        ns_v2_a = measure_flat_noise_std(v2_adapt, sx, sy, patch_sz)

        g_merged = measure_sobel_energy(rgb_merged, dx, dy, patch_sz)
        g_v1_f = measure_sobel_energy(rgb_v1_f, dx, dy, patch_sz)
        g_v1_a = measure_sobel_energy(rgb_v1_a, dx, dy, patch_sz)
        g_v2_f = measure_sobel_energy(rgb_v2_f, dx, dy, patch_sz)
        g_v2_a = measure_sobel_energy(rgb_v2_a, dx, dy, patch_sz)

        v1_rg, v1_bg = measure_shadow_color_cast_dn(v1_bayer, merged_bayer, cfa, sx, sy, patch_sz, scale_dn)
        v2_rg, v2_bg = measure_shadow_color_cast_dn(v2_bayer, merged_bayer, cfa, sx, sy, patch_sz, scale_dn)
        v2a_rg, v2a_bg = measure_shadow_color_cast_dn(v2_adapt, merged_bayer, cfa, sx, sy, patch_sz, scale_dn)

        panels = [
            ("1. Single RAW (RCD)", rgb_single),
            (f"2. HDR+ Phys (Neff={n_eff:.1f})", rgb_merged),
            ("3. ELD v1 (a=1.0)", rgb_v1_f),
            ("4. ELD v1 (adapt)", rgb_v1_a),
            ("5. HP3 v2 (a=1.0)", rgb_v2_f),
            ("6. HP3 v2 (adapt)", rgb_v2_a),
        ]
        for roi_kind, rx, ry in rois:
            out_grid = args.crops_dir / f"{name}_{roi_kind}_200pct.jpg"
            save_comparison_grid(
                panels,
                rx,
                ry,
                patch_size=patch_sz,
                display_scale=int(cfg["crops"]["display_scale"]),
                title=f"{label} | ROI: {roi_kind} ({rx},{ry}) | 200% Zoom (v1 vs v2)",
                out_path=out_grid,
                jpeg_quality=int(cfg["crops"]["jpeg_quality"]),
            )
            print(f"Saved crop grid: {out_grid.name}")

        row = {
            "scene": name,
            "label": label,
            "iso": int(m0.iso),
            "n_eff": round(n_eff, 2),
            "exp_gain": round(exp_gain, 2),
            "t_v1_s": round(t_v1, 2),
            "t_v2_s": round(t_v2, 2),
            "gain_merged_vs_single_db": round(red_db(ns_merged, ns_single), 2),
            "gain_v1_full_vs_merged_db": round(red_db(ns_v1_f, ns_merged), 2),
            "gain_v1_adapt_vs_merged_db": round(red_db(ns_v1_a, ns_merged), 2),
            "gain_v2_full_vs_merged_db": round(red_db(ns_v2_f, ns_merged), 2),
            "gain_v2_adapt_vs_merged_db": round(red_db(ns_v2_a, ns_merged), 2),
            "detail_ratio_v1_full": round(g_v1_f / max(g_merged, 1e-6), 3),
            "detail_ratio_v1_adapt": round(g_v1_a / max(g_merged, 1e-6), 3),
            "detail_ratio_v2_full": round(g_v2_f / max(g_merged, 1e-6), 3),
            "detail_ratio_v2_adapt": round(g_v2_a / max(g_merged, 1e-6), 3),
            "shadow_cast_v1_full_rg_dn": round(v1_rg, 4),
            "shadow_cast_v1_full_bg_dn": round(v1_bg, 4),
            "shadow_cast_v2_full_rg_dn": round(v2_rg, 4),
            "shadow_cast_v2_full_bg_dn": round(v2_bg, 4),
            "shadow_cast_v2_adapt_rg_dn": round(v2a_rg, 4),
            "shadow_cast_v2_adapt_bg_dn": round(v2a_bg, 4),
        }
        rows.append(row)
        print(
            f"[METRICS] {name}: shadow vs HDR+ -> "
            f"v1_f={row['gain_v1_full_vs_merged_db']:+.2f} dB, v2_f={row['gain_v2_full_vs_merged_db']:+.2f} dB, "
            f"v2_a={row['gain_v2_adapt_vs_merged_db']:+.2f} dB | "
            f"detail -> v1_f={row['detail_ratio_v1_full']:.3f}, v2_f={row['detail_ratio_v2_full']:.3f}, v2_a={row['detail_ratio_v2_adapt']:.3f} | "
            f"cast_v2_f=(RG:{v2_rg:+.4f}, BG:{v2_bg:+.4f}) DN"
        )

    sum_path = args.out_dir / "summary.json"
    sum_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved blind-test summary: {sum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
