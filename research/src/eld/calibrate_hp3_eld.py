#!/usr/bin/env python3
"""HP3 ELD Physical Noise Calibration from RawBurst v0.2.0 DARK SWEEP & PTC SWEEP.

Fits:
  - System gain K(ISO) [in DN/e- and normalized [0,1] units] from Photon Transfer Curve (PTC)
  - Read noise sigma_r(ISO) + Tukey-Lambda tail shape parameter lambda
  - Row banding noise sigma_row(ISO)
  - Black-level per CFA channel & temporal-mean FPN spatial std

Outputs:
  - manifests/hp3_eld_noise_profile_<zoom>x.json
  - reports/phase1_eld_calibration_<zoom>x.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from raw_io import _find_ifd_entries, _get_ifd_dict, pack_bayer_4ch


def _read_unnormalized_bayer(dng_path: Path) -> tuple[np.ndarray, list[float], float, str]:
    """Read raw sensor DN array (float32, NO black subtraction or clipping)."""
    import struct
    buf = dng_path.read_bytes()
    endian = "<" if buf[:2] == b"II" else ">"
    _, ifd0_off = struct.unpack_from(endian + "HI", buf, 2)
    ifd0 = _get_ifd_dict(buf, endian, ifd0_off)
    raw_ifd = ifd0
    for sub_off in ifd0.get(330, []) or []:
        cand = _get_ifd_dict(buf, endian, int(sub_off))
        if cand.get(262) == [32803] or 33422 in cand:
            raw_ifd = cand
            if (cand.get(256) or [0])[0] > 1000:
                break
    w = int(raw_ifd[256][0])
    h = int(raw_ifd[257][0])
    dt = np.dtype(endian + "u2")
    chunks = [buf[o : o + c] for o, c in zip(raw_ifd[273], raw_ifd[279])]
    arr = np.frombuffer(b"".join(chunks), dtype=dt).reshape(h, w).astype(np.float32)
    bl = [float(x) for x in raw_ifd.get(50714, ifd0.get(50714, [64.0] * 4))]
    if len(bl) == 1:
        bl = bl * 4
    wl = float(raw_ifd.get(50717, ifd0.get(50717, [1023.0]))[0])
    cfa_map = {0: "R", 1: "G", 2: "B"}
    cfa = "".join(cfa_map.get(int(v), "?") for v in raw_ifd.get(33422, [1, 2, 0, 1]))
    return arr, bl, wl, cfa


def _read_dng_noise_profile(dng_path: Path) -> list[float]:
    """Read DNG tag 51041 (NoiseProfile) [S, O, ...] from IFD0 if present."""
    import struct
    buf = dng_path.read_bytes()
    endian = "<" if buf[:2] == b"II" else ">"
    _, ifd0_off = struct.unpack_from(endian + "HI", buf, 2)
    ifd0 = _get_ifd_dict(buf, endian, ifd0_off)
    np_tag = ifd0.get(51041, [])
    return [float(v) for v in np_tag] if np_tag else []


def _fit_tukey_lambda_ppcc(inliers: np.ndarray) -> float:
    """Fast, singularity-free Tukey-Lambda tail-shape fit via PPCC."""
    vals = np.sort(np.asarray(inliers, dtype=np.float64))
    n = vals.size
    if n < 20:
        return 0.14
    max_pts = 2000
    if n > max_pts:
        idx = np.linspace(0, n - 1, max_pts, dtype=int)
        vals = vals[idx]
    vals = vals - vals.mean()
    y_norm = float(np.linalg.norm(vals))
    if y_norm < 1e-12:
        return 0.14
    vals = vals / y_norm

    m = vals.size
    p = (np.arange(1, m + 1, dtype=np.float64) - 0.5) / float(m)
    log_odds = np.log(p / (1.0 - p))
    one_minus_p = 1.0 - p

    def _quantiles(lam: float) -> np.ndarray:
        if abs(lam) < 1e-4:
            return log_odds
        return (np.power(p, lam) - np.power(one_minus_p, lam)) / lam

    def _corr(lam: float) -> float:
        q = _quantiles(lam)
        q = q - q.mean()
        qn = float(np.linalg.norm(q))
        if qn < 1e-12:
            return 0.0
        return float(np.dot(vals, q) / qn)

    grid = np.linspace(-0.35, 0.50, 171)
    # Vectorized grid evaluation
    small = np.abs(grid) < 1e-4
    q_mat = np.empty((grid.size, m), dtype=np.float64)
    if np.any(small):
        q_mat[small] = log_odds[None, :]
    if np.any(~small):
        g = grid[~small, None]
        q_mat[~small] = (np.power(p[None, :], g) - np.power(one_minus_p[None, :], g)) / g
    q_mat -= q_mat.mean(axis=1, keepdims=True)
    q_norms = np.linalg.norm(q_mat, axis=1)
    valid = q_norms > 1e-12
    corrs = np.zeros(grid.size, dtype=np.float64)
    corrs[valid] = (q_mat[valid] @ vals) / q_norms[valid]
    best_g = float(grid[int(np.argmax(corrs))])

    lo = max(-0.35, best_g - 0.02)
    hi = min(0.50, best_g + 0.02)
    res = optimize.minimize_scalar(lambda lam: -_corr(float(lam)), bounds=(lo, hi), method="bounded")
    best_lam = float(res.x) if res.success else best_g
    return float(np.clip(best_lam, -0.35, 0.50))


def _resolve_actual_iso(meta: dict[str, Any]) -> int:
    """Resolve actual sensor ISO from per-frame results (handles HAL clamping e.g. 12800 -> 6400)."""
    frame_isos = [int(f["iso"]) for f in meta.get("frames", []) if f.get("iso") is not None]
    raw_iso = int(round(float(np.mean(frame_isos)))) if frame_isos else int(meta["lockedIso"])
    std_steps = (100, 200, 400, 800, 1200, 1600, 3200, 6400, 12800)
    for step in std_steps:
        if abs(raw_iso - step) <= 0.02 * step:
            return step
    return raw_iso


def _central_autocorr_xy(dc: np.ndarray) -> tuple[float, float]:
    """Compute spatial lag-1 autocorrelation (rho_x1, rho_y1) on a central patch."""
    h, w = dc.shape
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    patch = dc[y0:y1, x0:x1].astype(np.float64, copy=False)
    patch = patch - float(patch.mean())
    var0 = float(np.var(patch))
    if var0 < 1e-12:
        return 0.0, 0.0
    rho_x = float(np.mean(patch[:, :-1] * patch[:, 1:]) / var0)
    rho_y = float(np.mean(patch[:-1, :] * patch[1:, :]) / var0)
    return rho_x, rho_y


def analyze_dark_burst(burst_dir: Path) -> dict[str, Any]:
    """Extract black level, FPN, row noise sigma_row, read noise sigma_r, and Tukey-Lambda."""
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    if len(dngs) < 2:
        raise ValueError(f"Need >=2 dark frames in {burst_dir}")
    meta = json.loads((burst_dir / "burst_meta.json").read_text(encoding="utf-8"))
    iso = _resolve_actual_iso(meta)
    req_iso = int(meta.get("lockedIso", iso))

    frames_4ch = []
    bl_nom = 64.0
    wl_nom = 1023.0
    cfa = "GBRG"
    for p in dngs:
        arr, bl, wl, cfa = _read_unnormalized_bayer(p)
        bl_nom = float(np.mean(bl))
        wl_nom = wl
        frames_4ch.append(pack_bayer_4ch(arr, cfa))
    stack = np.stack(frames_4ch, axis=0)  # (N, H2, W2, 4) in raw DN
    n, h2, w2, _ = stack.shape

    # Temporal mean cancels random noise -> exposes true black level & FPN
    mean_frame = stack.mean(axis=0)
    bl_meas = [float(mean_frame[..., c].mean()) for c in range(4)]
    fpn_std = [float(mean_frame[..., c].std()) for c in range(4)]

    # Use frame differences divided by sqrt(2) to completely cancel FPN
    diff_pairs = []
    for i in range(0, n - 1, 2):
        diff_pairs.append((stack[i] - stack[i + 1]) / np.sqrt(2.0))
    diffs = np.stack(diff_pairs, axis=0)  # (P, H2, W2, 4)

    sigma_row_ch = []
    sigma_read_ch = []
    all_residuals = []
    for c in range(4):
        dc = diffs[..., c]  # (P, H2, W2)
        # Row means over width
        row_means = dc.mean(axis=-1)  # (P, H2)
        var_row_raw = float(np.var(row_means))
        # Remove row means to isolate pixel-level read noise
        res = dc - row_means[..., None]
        # Robust MAD estimate rejects hot pixels
        med = float(np.median(res))
        mad_std = float(np.median(np.abs(res - med)) * 1.4826)
        # Subtract white-noise leakage into row mean (var_read / W2)
        var_row = max(1e-8, var_row_raw - (mad_std ** 2) / float(w2))
        sigma_row_ch.append(float(np.sqrt(var_row)))
        sigma_read_ch.append(mad_std)
        # Subsample central area for Tukey-Lambda fit
        sub = res[:, h2 // 4 : 3 * h2 // 4, w2 // 4 : 3 * w2 // 4].ravel()
        all_residuals.append(sub[:: max(1, sub.size // 4000)])

    sample = np.concatenate(all_residuals)
    # Clip extreme hot-pixel outliers (> 8 sigma) before tail-shape fit
    s_med = float(np.median(sample))
    s_mad = float(np.median(np.abs(sample - s_med)) * 1.4826)
    inliers = sample[np.abs(sample - s_med) < 8.0 * max(s_mad, 1e-4)]
    lam = _fit_tukey_lambda_ppcc(inliers)

    scale = max(1.0, wl_nom - bl_nom)
    return {
        "iso": iso,
        "requested_iso": req_iso,
        "cfa": cfa,
        "n_frames": n,
        "black_level_dn": bl_meas,
        "white_level_dn": wl_nom,
        "scale_dn": scale,
        "fpn_std_dn": fpn_std,
        "sigma_row_dn": float(np.mean(sigma_row_ch)),
        "sigma_read_dn": float(np.mean(sigma_read_ch)),
        "sigma_row_norm": float(np.mean(sigma_row_ch)) / scale,
        "sigma_read_norm": float(np.mean(sigma_read_ch)) / scale,
        "tukey_lambda": lam,
        "folder": burst_dir.name,
    }


def _fit_channel_theil_sen(mu_arr: np.ndarray, var_arr: np.ndarray, n_bins: int = 30) -> tuple[float, float, int]:
    """Quantile-binned robust Theil-Sen slope/intercept for a single CFA channel."""
    edges = np.unique(np.quantile(mu_arr, np.linspace(0.0, 1.0, n_bins + 1)))
    bin_mu = []
    bin_var = []
    for b_idx in range(len(edges) - 1):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        if b_idx == len(edges) - 2:
            mask = (mu_arr >= lo) & (mu_arr <= hi)
        else:
            mask = (mu_arr >= lo) & (mu_arr < hi)
        if int(mask.sum()) >= 5:
            bin_mu.append(float(np.median(mu_arr[mask])))
            bin_var.append(float(np.median(var_arr[mask])))
    if len(bin_mu) >= 2:
        res = stats.theilslopes(np.array(bin_var), np.array(bin_mu))
    else:
        res = stats.theilslopes(var_arr[:2000], mu_arr[:2000])
    return max(1e-4, float(res.slope)), float(res.intercept), int(len(bin_mu))


def analyze_ptc_burst(burst_dir: Path, bl_override: list[float] | None = None) -> dict[str, Any]:
    """Fit per-channel system gain K [DN/e-] (pixel & 4x4 low-freq PSD) from flat-field pairs."""
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    if len(dngs) < 2:
        raise ValueError(f"Need >=2 PTC frames in {burst_dir}")
    meta = json.loads((burst_dir / "burst_meta.json").read_text(encoding="utf-8"))
    iso = _resolve_actual_iso(meta)
    req_iso = int(meta.get("lockedIso", iso))

    np_tag = _read_dng_noise_profile(dngs[0])
    blk = 32
    sub_blk = 4
    n_sub = blk // sub_blk
    sub_area = float(sub_blk * sub_blk)

    mus_ch: list[list[float]] = [[], [], [], []]
    vpx_ch: list[list[float]] = [[], [], [], []]
    vlf_ch: list[list[float]] = [[], [], [], []]
    rho_x_acc: list[list[float]] = [[], [], [], []]
    rho_y_acc: list[list[float]] = [[], [], [], []]

    wl = 1023.0
    bl_use = bl_override if bl_override is not None else [64.0] * 4
    n_pairs = 0
    for i in range(0, len(dngs) - 1, 2):
        arr0, bl, wl, cfa = _read_unnormalized_bayer(dngs[i])
        arr1, _, _, _ = _read_unnormalized_bayer(dngs[i + 1])
        if bl_override is None:
            bl_use = bl
        f0 = pack_bayer_4ch(arr0, cfa)
        f1 = pack_bayer_4ch(arr1, cfa)
        h2, w2, _ = f0.shape
        n_pairs += 1
        for c in range(4):
            c0 = f0[..., c] - bl_use[c]
            c1 = f1[..., c] - bl_use[c]
            rx, ry = _central_autocorr_xy((c0 - c1) / np.sqrt(2.0))
            rho_x_acc[c].append(rx)
            rho_y_acc[c].append(ry)
            for y in range(0, h2 - blk + 1, blk):
                for x in range(0, w2 - blk + 1, blk):
                    b0 = c0[y : y + blk, x : x + blk]
                    b1 = c1[y : y + blk, x : x + blk]
                    m0 = float(b0.mean())
                    m1 = float(b1.mean())
                    mu = 0.5 * (m0 + m1)
                    # Pairwise diff eliminates vignetting/LSC and FPN; guard against flicker/motion
                    if 20.0 < mu < 0.85 * (wl - bl_use[c]) and abs(m0 - m1) < (0.03 * mu + 4.0):
                        diff = b0 - b1
                        mus_ch[c].append(mu)
                        vpx_ch[c].append(float(0.5 * np.var(diff)))
                        sub = diff.reshape(n_sub, sub_blk, n_sub, sub_blk).mean(axis=(1, 3))
                        vlf_ch[c].append(float(0.5 * np.var(sub, ddof=1) * sub_area))

    k_px_ch: list[float] = []
    k_lf_ch: list[float] = []
    int_px_ch: list[float] = []
    int_lf_ch: list[float] = []
    rho_x1_ch: list[float] = []
    rho_y1_ch: list[float] = []
    total_blocks = 0
    total_bins = 0
    mu_min_all = float("inf")
    mu_max_all = float("-inf")
    mu_samp_all: list[float] = []
    vpx_samp_all: list[float] = []
    vlf_samp_all: list[float] = []
    ch_samp_all: list[int] = []

    for c in range(4):
        if len(mus_ch[c]) < 10:
            raise RuntimeError(f"Too few valid unsaturated flat-field blocks in {burst_dir} ch={c} ({len(mus_ch[c])})")
        mu_a = np.array(mus_ch[c], dtype=np.float64)
        vpx_a = np.array(vpx_ch[c], dtype=np.float64)
        vlf_a = np.array(vlf_ch[c], dtype=np.float64)
        kp, ip, nb = _fit_channel_theil_sen(mu_a, vpx_a, n_bins=30)
        kl, il, _ = _fit_channel_theil_sen(mu_a, vlf_a, n_bins=30)
        k_px_ch.append(kp)
        k_lf_ch.append(kl)
        int_px_ch.append(ip)
        int_lf_ch.append(il)
        rho_x1_ch.append(float(np.mean(rho_x_acc[c])))
        rho_y1_ch.append(float(np.mean(rho_y_acc[c])))
        total_blocks += int(mu_a.size)
        total_bins += nb
        mu_min_all = min(mu_min_all, float(mu_a.min()))
        mu_max_all = max(mu_max_all, float(mu_a.max()))
        step = max(1, mu_a.size // 60)
        mu_samp_all.extend(mu_a[::step].tolist())
        vpx_samp_all.extend(vpx_a[::step].tolist())
        vlf_samp_all.extend(vlf_a[::step].tolist())
        ch_samp_all.extend([c] * len(mu_a[::step]))

    k_px_dn = float(np.mean(k_px_ch))
    k_lf_dn = float(np.mean(k_lf_ch))
    int_px_dn = float(np.mean(int_px_ch))
    int_lf_dn = float(np.mean(int_lf_ch))
    rho_mean = float(np.mean(rho_x1_ch + rho_y1_ch))
    scale = max(1.0, wl - float(np.mean(bl_use)))
    dng_k_dn = float(np_tag[0] * scale) if len(np_tag) >= 1 and np_tag[0] > 0 else None
    return {
        "iso": iso,
        "requested_iso": req_iso,
        "k_px_dn": k_px_dn,
        "k_lf_dn": k_lf_dn,
        "k_px_per_ch": k_px_ch,
        "k_lf_per_ch": k_lf_ch,
        "int_px_per_ch": int_px_ch,
        "int_lf_per_ch": int_lf_ch,
        "rho_x1_per_ch": rho_x1_ch,
        "rho_y1_per_ch": rho_y1_ch,
        "rho_mean": rho_mean,
        "k_dn": k_px_dn,
        "k_norm": k_px_dn / scale,
        "dng_k_dn": dng_k_dn,
        "intercept_dn2": int_px_dn,
        "intercept_lf_dn2": int_lf_dn,
        "mu_min": mu_min_all,
        "mu_max": mu_max_all,
        "n_blocks": int(total_blocks),
        "n_pairs": int(n_pairs),
        "n_bins": int(total_bins),
        "folder": burst_dir.name,
        "folders": [burst_dir.name],
        "mu_sample": mu_samp_all,
        "var_sample": vpx_samp_all,
        "var_lf_sample": vlf_samp_all,
        "ch_sample": ch_samp_all,
    }


def fit_eld_profile(
    dark_results: list[dict[str, Any]],
    ptc_results: list[dict[str, Any]],
    zoom_label: str,
    out_json: Path,
    out_plot: Path,
    ptc_mode: str = "auto",
    exclude_ptc_isos: list[int] | None = None,
    dark_folders_used: list[str] | None = None,
    ptc_folders_used: list[str] | None = None,
    sensor_name: str = "Samsung HP3 (Meizu 21 Cam 0)",
) -> dict[str, Any]:
    dark_sorted = sorted(dark_results, key=lambda d: d["iso"])
    ptc_sorted = sorted(ptc_results, key=lambda d: d["iso"])
    excl_set = set(exclude_ptc_isos or [])
    scale_dn = float(dark_sorted[0]["scale_dn"])

    rho_mean_global = float(np.mean([p["rho_mean"] for p in ptc_sorted]))
    if ptc_mode == "auto":
        ptc_mode_used = "lowfreq" if rho_mean_global > 0.08 else "pixel"
    else:
        ptc_mode_used = ptc_mode

    for p in ptc_sorted:
        k_active = float(p["k_lf_dn"] if ptc_mode_used == "lowfreq" else p["k_px_dn"])
        p["k_dn"] = k_active
        p["k_norm"] = k_active / scale_dn
        p["excluded_from_fit"] = int(p["iso"]) in excl_set

    ptc_fit = [p for p in ptc_sorted if not p["excluded_from_fit"]]
    if len(ptc_fit) < 2:
        raise ValueError(f"Need >=2 non-excluded PTC ISOs for K(ISO) fit (got {len(ptc_fit)})")

    ptc_isos = np.array([d["iso"] for d in ptc_fit], dtype=np.float64)
    ptc_k = np.array([d["k_dn"] for d in ptc_fit], dtype=np.float64)

    # Fit K(ISO) = k1 * ISO + k0 (linear in analog gain)
    k_slope, k_int = np.polyfit(ptc_isos, ptc_k, 1)
    k_pred_ptc = k_slope * ptc_isos + k_int
    ss_res = float(np.sum((ptc_k - k_pred_ptc) ** 2))
    ss_tot = float(np.sum((ptc_k - ptc_k.mean()) ** 2))
    k_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    def pred_k(iso: float) -> float:
        return max(1e-4, float(k_slope * iso + k_int))

    # Map dark points to K and fit ELD laws
    d_isos = np.array([d["iso"] for d in dark_sorted], dtype=np.float64)
    d_k = np.array([pred_k(i) for i in d_isos], dtype=np.float64)
    d_sr = np.maximum(np.array([d["sigma_read_dn"] for d in dark_sorted], dtype=np.float64), 1e-4)
    d_srow = np.maximum(np.array([d["sigma_row_dn"] for d in dark_sorted], dtype=np.float64), 1e-4)

    log_k = np.log(d_k)
    sr_a, sr_b = np.polyfit(log_k, np.log(d_sr), 1) if len(log_k) >= 2 else (0.0, float(np.log(d_sr[0])))
    srow_a, srow_b = np.polyfit(log_k, np.log(d_srow), 1) if len(log_k) >= 2 else (0.0, float(np.log(d_srow[0])))

    # Physically exact quadrature read-noise fit: sigma_r^2 = sigma_pre_e^2 * K^2 + sigma_post_dn^2
    if len(d_k) >= 2:
        X = np.column_stack([d_k ** 2, np.ones_like(d_k)])
        y = d_sr ** 2
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        if coef[0] < 1e-8 or coef[1] < 1e-8:
            # Constrained non-negative fallback
            coef, _ = optimize.nnls(X, y)
        c_pre = max(1e-8, float(coef[0]))
        c_post = max(1e-8, float(coef[1]))
    else:
        c_pre = max(1e-8, float((d_sr[0] / d_k[0]) ** 2 * 0.5))
        c_post = max(1e-8, float((d_sr[0] ** 2) * 0.5))
    sigma_pre_e = float(np.sqrt(c_pre))
    sigma_post_dn = float(np.sqrt(c_post))

    # Prefer high-ISO dark bursts (sigma_read_dn >= 0.9) where 10-bit quantization ties don't bias tail shape
    hi_lams = [float(d["tukey_lambda"]) for d in dark_sorted if float(d["sigma_read_dn"]) >= 0.9]
    lam_med = float(np.median(hi_lams)) if hi_lams else float(np.median([d["tukey_lambda"] for d in dark_sorted]))

    drop_plot_keys = ("mu_sample", "var_sample", "var_lf_sample", "ch_sample", "folders")
    profile = {
        "sensor": sensor_name,
        "zoom_mode": zoom_label,
        "cfa": dark_sorted[0]["cfa"],
        "white_level_dn": float(dark_sorted[0]["white_level_dn"]),
        "black_level_dn_mean": float(np.mean([np.mean(d["black_level_dn"]) for d in dark_sorted])),
        "scale_dn": scale_dn,
        "ptc_mode_used": ptc_mode_used,
        "spatial_autocorr_mean": rho_mean_global,
        "ptc_excluded_isos": sorted(excl_set),
        "k_linear_dn": {"slope": float(k_slope), "intercept": float(k_int), "r2": k_r2},
        "sigma_read_quad_dn": {"sigma_pre_e": sigma_pre_e, "sigma_post_dn": sigma_post_dn},
        "sigma_read_log_k_dn": {"a": float(sr_a), "b": float(sr_b)},
        "sigma_row_log_k_dn": {"a": float(srow_a), "b": float(srow_b)},
        "tukey_lambda_median": lam_med,
        "dark_folders_used": dark_folders_used if dark_folders_used is not None else [d["folder"] for d in dark_sorted],
        "ptc_folders_used": ptc_folders_used if ptc_folders_used is not None else [f for p in ptc_sorted for f in p.get("folders", [p["folder"]])],
        "dark_measurements": dark_sorted,
        "ptc_measurements": [
            {k: v for k, v in p.items() if k not in drop_plot_keys} for p in ptc_sorted
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(profile, indent=2) + "\n")

    # Diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax = axes[0]
    y_key = "var_lf_sample" if ptc_mode_used == "lowfreq" else "var_sample"
    y_label = "4x4 Low-Freq PSD Var (DN^2)" if ptc_mode_used == "lowfreq" else "Temporal Pixel Var (DN^2)"
    for p in ptc_sorted:
        xs = np.array(p["mu_sample"], dtype=np.float64)
        ys = np.array(p[y_key], dtype=np.float64)
        chs = np.array(p["ch_sample"], dtype=np.int32)
        rb_mask = (chs == 0) | (chs == 3)
        tag = f"ISO {p['iso']} (K={p['k_dn']:.3f}{'*' if p['excluded_from_fit'] else ''})"
        sc_pt = ax.scatter(xs[rb_mask], ys[rb_mask], s=9, alpha=0.55, marker="o", label=f"{tag} R/B")
        ax.scatter(xs[~rb_mask], ys[~rb_mask], s=9, alpha=0.45, marker="^", color=sc_pt.get_facecolor()[0])
    ax.set_title(f"PTC Flat-Field ({zoom_label}, mode={ptc_mode_used}, o=R/B ^=G)")
    ax.set_xlabel("Signal mu (DN)")
    ax.set_ylabel(y_label)
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ptc_isos, ptc_k, "o-", label=f"Active K ({ptc_mode_used})")
    iso_min_plot = min(p["iso"] for p in ptc_sorted)
    iso_max_plot = max(p["iso"] for p in ptc_sorted)
    iso_grid = np.linspace(iso_min_plot, iso_max_plot, 100)
    ax.plot(iso_grid, k_slope * iso_grid + k_int, "--", label=f"Fit (R^2={k_r2:.5f}): {k_slope:.2e}*ISO+{k_int:+.3f}")
    excl_pts = [(p["iso"], p["k_dn"]) for p in ptc_sorted if p["excluded_from_fit"]]
    if excl_pts:
        ex, ey = zip(*excl_pts)
        ax.plot(ex, ey, "o", markersize=9, markerfacecolor="none", markeredgewidth=2, color="tab:orange", label="Excluded ISO")
    if ptc_mode_used == "lowfreq":
        all_isos = [p["iso"] for p in ptc_sorted]
        all_kpx = [p["k_px_dn"] for p in ptc_sorted]
        ax.plot(all_isos, all_kpx, "s:", color="gray", alpha=0.8, label="Ref K_px (pixel)")
    dng_pts = [(p["iso"], p["dng_k_dn"]) for p in ptc_sorted if p.get("dng_k_dn") is not None]
    if dng_pts:
        dx, dy = zip(*dng_pts)
        ax.plot(dx, dy, "x", markersize=8, markeredgewidth=2, color="tab:red", label="DNG NoiseProfile K")
    ax.set_title(f"System Gain K(ISO) [rho={rho_mean_global:.3f}]")
    ax.set_xlabel("ISO")
    ax.set_ylabel("K (DN / e-)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.loglog(d_k, d_sr, "o", label="Read sigma_r (meas)")
    ax.loglog(d_k, d_srow, "s", label=f"Row sigma_row (meas, a={srow_a:.2f})")
    k_grid = np.geomspace(d_k.min(), d_k.max(), 80)
    sr_quad_curve = np.hypot(sigma_pre_e * k_grid, sigma_post_dn)
    ax.loglog(
        k_grid,
        sr_quad_curve,
        "-",
        color="tab:blue",
        alpha=0.85,
        label=f"Quad fit (pre={sigma_pre_e:.2f}e-, post={sigma_post_dn:.2f}DN)",
    )
    ax.loglog(k_grid, np.exp(srow_b) * (k_grid ** srow_a), "--", color="tab:orange", alpha=0.85)
    ax.set_title(f"ELD Read/Row Noise (lambda={lam_med:.2f})")
    ax.set_xlabel("K (DN / e-)")
    ax.set_ylabel("Noise std (DN)")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_plot, dpi=130)
    plt.close(fig)
    return profile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("local_data/raw_datasets"))
    parser.add_argument("--zoom", type=str, default="1.0", help="Folder zoom tag e.g. 1.0 or 2.0")
    parser.add_argument("--cam", type=str, default=None, help="Optional camera ID filter e.g. 0 or 3")
    parser.add_argument("--zoom-label", type=str, default=None, help="Output zoom_mode label e.g. 0.7x (defaults to <zoom>x)")
    parser.add_argument("--sensor-name", type=str, default="Samsung HP3 (Meizu 21 Cam 0)", help="Sensor name stored in output JSON")
    parser.add_argument("--ptc-mode", choices=("auto", "pixel", "lowfreq"), default="auto", help="PTC gain estimator mode")
    parser.add_argument("--exclude-ptc-iso", action="append", type=int, default=[], help="Exclude ISO from linear K(ISO) fit")
    parser.add_argument("--exclude-pattern", action="append", default=[], help="Substring to exclude matching burst folders")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-plot", type=Path, default=None)
    args = parser.parse_args()

    zoom_label = args.zoom_label or f"{args.zoom}x"
    out_json = args.out_json or Path(f"manifests/hp3_eld_noise_profile_{args.zoom}x.json")
    out_plot = args.out_plot or Path(f"reports/phase1_eld_calibration_{args.zoom}x.png")

    cam_re = re.escape(args.cam) if args.cam is not None else r"\d+"
    dark_pat = re.compile(rf"^calib_dark_iso\d+_cam{cam_re}_{re.escape(args.zoom)}x_")
    ptc_pat = re.compile(rf"^calib_ptc_iso\d+_cam{cam_re}_{re.escape(args.zoom)}x_")

    def _excluded(name: str) -> bool:
        return any(pat in name for pat in args.exclude_pattern)

    dark_dirs = sorted([d for d in args.raw_dir.iterdir() if d.is_dir() and dark_pat.match(d.name) and not _excluded(d.name)])
    ptc_dirs = sorted([d for d in args.raw_dir.iterdir() if d.is_dir() and ptc_pat.match(d.name) and not _excluded(d.name)])

    if not dark_dirs or not ptc_dirs:
        print(f"[ERROR] Missing sweeps for zoom={args.zoom}x in {args.raw_dir}: dark={len(dark_dirs)}, ptc={len(ptc_dirs)}")
        return 1

    print(f"Found {len(dark_dirs)} dark bursts, {len(ptc_dirs)} PTC bursts for {args.zoom}x")

    # Group by ISO: for dark bursts, pick the cleanest (lowest mean DN = least light leak) per ISO;
    # for PTC bursts, pool unsaturated (mu, var) blocks across all sweeps per ISO for tight K(ISO).
    dark_by_iso: dict[int, list[dict[str, Any]]] = {}
    for d in dark_dirs:
        res = analyze_dark_burst(d)
        dark_by_iso.setdefault(res["iso"], []).append(res)
    dark_results = []
    for iso, items in sorted(dark_by_iso.items()):
        items.sort(key=lambda r: float(np.mean(r["black_level_dn"])))
        chosen = items[0]
        if len(items) > 1:
            print(
                f"  [DARK ISO {iso}] {len(items)} sweeps -> picked {chosen['folder']} "
                f"(meanBL={np.mean(chosen['black_level_dn']):.2f} DN, sr={chosen['sigma_read_dn']:.3f})"
            )
        dark_results.append(chosen)

    bl_ref = dark_results[0]["black_level_dn"]

    ptc_by_iso: dict[int, list[dict[str, Any]]] = {}
    for d in ptc_dirs:
        try:
            res = analyze_ptc_burst(d, bl_override=bl_ref)
            ptc_by_iso.setdefault(res["iso"], []).append(res)
        except Exception as e:
            print(f"  [WARN] Skipping PTC burst {d.name}: {e}")

    ptc_results = []
    ptc_folders_used: list[str] = []
    for iso, items in sorted(ptc_by_iso.items()):
        for x in items:
            ptc_folders_used.extend(x.get("folders", [x["folder"]]))
        if len(items) == 1:
            ptc_results.append(items[0])
        else:
            # Weighted average by block count for robustness
            total_blk = sum(x["n_blocks"] for x in items)
            k_px_w = sum(x["k_px_dn"] * x["n_blocks"] for x in items) / total_blk
            k_lf_w = sum(x["k_lf_dn"] * x["n_blocks"] for x in items) / total_blk
            int_px_w = sum(x["intercept_dn2"] * x["n_blocks"] for x in items) / total_blk
            int_lf_w = sum(x["intercept_lf_dn2"] * x["n_blocks"] for x in items) / total_blk
            k_px_ch_w = [sum(x["k_px_per_ch"][c] * x["n_blocks"] for x in items) / total_blk for c in range(4)]
            k_lf_ch_w = [sum(x["k_lf_per_ch"][c] * x["n_blocks"] for x in items) / total_blk for c in range(4)]
            int_px_ch_w = [sum(x["int_px_per_ch"][c] * x["n_blocks"] for x in items) / total_blk for c in range(4)]
            int_lf_ch_w = [sum(x["int_lf_per_ch"][c] * x["n_blocks"] for x in items) / total_blk for c in range(4)]
            rho_x1_ch_w = [float(np.mean([x["rho_x1_per_ch"][c] for x in items])) for c in range(4)]
            rho_y1_ch_w = [float(np.mean([x["rho_y1_per_ch"][c] for x in items])) for c in range(4)]
            rho_mean_w = float(np.mean(rho_x1_ch_w + rho_y1_ch_w))
            dng_vals = [x["dng_k_dn"] for x in items if x.get("dng_k_dn") is not None]
            dng_k_avg = float(np.mean(dng_vals)) if dng_vals else None
            scale_dn = float(dark_results[0]["scale_dn"])
            mu_all = [v for x in items for v in x["mu_sample"]]
            vpx_all = [v for x in items for v in x["var_sample"]]
            vlf_all = [v for x in items for v in x["var_lf_sample"]]
            ch_all = [v for x in items for v in x["ch_sample"]]
            step = max(1, len(mu_all) // 240)
            ptc_results.append({
                "iso": iso,
                "requested_iso": int(items[0].get("requested_iso", iso)),
                "k_px_dn": float(k_px_w),
                "k_lf_dn": float(k_lf_w),
                "k_px_per_ch": k_px_ch_w,
                "k_lf_per_ch": k_lf_ch_w,
                "int_px_per_ch": int_px_ch_w,
                "int_lf_per_ch": int_lf_ch_w,
                "rho_x1_per_ch": rho_x1_ch_w,
                "rho_y1_per_ch": rho_y1_ch_w,
                "rho_mean": rho_mean_w,
                "k_dn": float(k_px_w),
                "k_norm": float(k_px_w / scale_dn),
                "dng_k_dn": dng_k_avg,
                "intercept_dn2": float(int_px_w),
                "intercept_lf_dn2": float(int_lf_w),
                "mu_min": min(x["mu_min"] for x in items),
                "mu_max": max(x["mu_max"] for x in items),
                "n_blocks": int(total_blk),
                "n_pairs": sum(x.get("n_pairs", 1) for x in items),
                "folder": f"{len(items)} sweeps pooled",
                "folders": [f for x in items for f in x.get("folders", [x["folder"]])],
                "mu_sample": mu_all[::step],
                "var_sample": vpx_all[::step],
                "var_lf_sample": vlf_all[::step],
                "ch_sample": ch_all[::step],
            })
            dng_msg = f" (DNG={dng_k_avg:.4f})" if dng_k_avg else ""
            print(f"  [PTC ISO {iso}] pooled {len(items)} sweeps ({total_blk} blocks) -> K_px={k_px_w:.4f} K_lf={k_lf_w:.4f} rho={rho_mean_w:.3f}{dng_msg}")

    if not ptc_results:
        print("[ERROR] No valid unsaturated PTC bursts found!")
        return 1

    profile = fit_eld_profile(
        dark_results,
        ptc_results,
        zoom_label,
        out_json,
        out_plot,
        ptc_mode=args.ptc_mode,
        exclude_ptc_isos=args.exclude_ptc_iso,
        dark_folders_used=[d["folder"] for d in dark_results],
        ptc_folders_used=ptc_folders_used,
        sensor_name=args.sensor_name,
    )
    print(f"[OK] Saved ELD profile: {out_json}")
    print(f"[OK] Saved diagnostic plot: {out_plot}")
    print(f"     ptc_mode_used = {profile['ptc_mode_used']} (rho_mean={profile['spatial_autocorr_mean']:.3f}, excluded={profile['ptc_excluded_isos']})")
    print(f"     K(ISO) = {profile['k_linear_dn']['slope']:.3e} * ISO + {profile['k_linear_dn']['intercept']:+.4f} DN/e- (R^2={profile['k_linear_dn']['r2']:.5f})")
    print(f"     sigma_read_quad: pre={profile['sigma_read_quad_dn']['sigma_pre_e']:.3f} e-, post={profile['sigma_read_quad_dn']['sigma_post_dn']:.3f} DN")
    print(f"     tukey_lambda = {profile['tukey_lambda_median']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
