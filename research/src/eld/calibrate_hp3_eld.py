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
from scipy import stats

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


def analyze_dark_burst(burst_dir: Path) -> dict[str, Any]:
    """Extract black level, FPN, row noise sigma_row, read noise sigma_r, and Tukey-Lambda."""
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    if len(dngs) < 2:
        raise ValueError(f"Need >=2 dark frames in {burst_dir}")
    meta = json.loads((burst_dir / "burst_meta.json").read_text(encoding="utf-8"))
    iso = int(meta["lockedIso"])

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
    lam = 0.14  # Gaussian approximation default
    try:
        # tukeylambda.fit can be slow; subsample to 4000 points
        fit_sub = inliers[:: max(1, inliers.size // 4000)]
        lam_est, _, _ = stats.tukeylambda.fit(fit_sub, 0.14)
        lam = float(np.clip(lam_est, -0.5, 1.0))
    except Exception:
        pass

    scale = max(1.0, wl_nom - bl_nom)
    return {
        "iso": iso,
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


def analyze_ptc_burst(burst_dir: Path, bl_override: list[float] | None = None) -> dict[str, Any]:
    """Fit system gain K [DN/e-] from flat-field pairwise difference blocks."""
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    if len(dngs) < 2:
        raise ValueError(f"Need >=2 PTC frames in {burst_dir}")
    meta = json.loads((burst_dir / "burst_meta.json").read_text(encoding="utf-8"))
    iso = int(meta["lockedIso"])

    arr0, bl, wl, cfa = _read_unnormalized_bayer(dngs[0])
    arr1, _, _, _ = _read_unnormalized_bayer(dngs[1])
    bl_use = bl_override if bl_override is not None else bl
    f0 = pack_bayer_4ch(arr0, cfa)
    f1 = pack_bayer_4ch(arr1, cfa)
    h2, w2, _ = f0.shape

    blk = 32
    mus = []
    vars_ = []
    for c in range(4):
        c0 = f0[..., c] - bl_use[c]
        c1 = f1[..., c] - bl_use[c]
        for y in range(0, h2 - blk + 1, blk):
            for x in range(0, w2 - blk + 1, blk):
                b0 = c0[y : y + blk, x : x + blk]
                b1 = c1[y : y + blk, x : x + blk]
                mu = float(0.5 * (b0.mean() + b1.mean()))
                # Pairwise diff eliminates vignetting/LSC and FPN
                if 20.0 < mu < 0.85 * (wl - bl_use[c]):
                    v = float(0.5 * np.var(b0 - b1))
                    mus.append(mu)
                    vars_.append(v)

    if len(mus) < 10:
        raise RuntimeError(f"Too few valid unsaturated flat-field blocks in {burst_dir} ({len(mus)})")

    mu_arr = np.array(mus, dtype=np.float64)
    var_arr = np.array(vars_, dtype=np.float64)
    # Robust linear regression: var = K * mu + intercept
    res = stats.theilslopes(var_arr, mu_arr)
    k_dn = max(1e-4, float(res.slope))
    intercept = float(res.intercept)
    scale = max(1.0, wl - float(np.mean(bl_use)))
    return {
        "iso": iso,
        "k_dn": k_dn,
        "k_norm": k_dn / scale,
        "intercept_dn2": intercept,
        "mu_min": float(mu_arr.min()),
        "mu_max": float(mu_arr.max()),
        "n_blocks": int(len(mus)),
        "folder": burst_dir.name,
        "mu_sample": mu_arr[:: max(1, len(mu_arr) // 200)].tolist(),
        "var_sample": var_arr[:: max(1, len(var_arr) // 200)].tolist(),
    }


def fit_eld_profile(
    dark_results: list[dict[str, Any]],
    ptc_results: list[dict[str, Any]],
    zoom_label: str,
    out_json: Path,
    out_plot: Path,
) -> dict[str, Any]:
    dark_sorted = sorted(dark_results, key=lambda d: d["iso"])
    ptc_sorted = sorted(ptc_results, key=lambda d: d["iso"])

    ptc_isos = np.array([d["iso"] for d in ptc_sorted], dtype=np.float64)
    ptc_k = np.array([d["k_dn"] for d in ptc_sorted], dtype=np.float64)
    scale_dn = float(dark_sorted[0]["scale_dn"])

    # Fit K(ISO) = k1 * ISO + k0 (linear in analog gain)
    if len(ptc_isos) >= 2:
        k_slope, k_int = np.polyfit(ptc_isos, ptc_k, 1)
    else:
        k_slope, k_int = float(ptc_k[0] / ptc_isos[0]), 0.0

    def pred_k(iso: float) -> float:
        return max(1e-4, float(k_slope * iso + k_int))

    # Map dark points to K and fit log-linear ELD laws
    d_isos = np.array([d["iso"] for d in dark_sorted], dtype=np.float64)
    d_k = np.array([pred_k(i) for i in d_isos], dtype=np.float64)
    d_sr = np.maximum(np.array([d["sigma_read_dn"] for d in dark_sorted], dtype=np.float64), 1e-4)
    d_srow = np.maximum(np.array([d["sigma_row_dn"] for d in dark_sorted], dtype=np.float64), 1e-4)

    log_k = np.log(d_k)
    sr_a, sr_b = np.polyfit(log_k, np.log(d_sr), 1) if len(log_k) >= 2 else (0.0, float(np.log(d_sr[0])))
    srow_a, srow_b = np.polyfit(log_k, np.log(d_srow), 1) if len(log_k) >= 2 else (0.0, float(np.log(d_srow[0])))
    lam_med = float(np.median([d["tukey_lambda"] for d in dark_sorted]))

    profile = {
        "sensor": "Samsung HP3 (Meizu 21 Cam 0)",
        "zoom_mode": zoom_label,
        "cfa": dark_sorted[0]["cfa"],
        "white_level_dn": float(dark_sorted[0]["white_level_dn"]),
        "black_level_dn_mean": float(np.mean([np.mean(d["black_level_dn"]) for d in dark_sorted])),
        "scale_dn": scale_dn,
        "k_linear_dn": {"slope": float(k_slope), "intercept": float(k_int)},
        "sigma_read_log_k_dn": {"a": float(sr_a), "b": float(sr_b)},
        "sigma_row_log_k_dn": {"a": float(srow_a), "b": float(srow_b)},
        "tukey_lambda_median": lam_med,
        "dark_measurements": dark_sorted,
        "ptc_measurements": [
            {k: v for k, v in p.items() if k not in ("mu_sample", "var_sample")} for p in ptc_sorted
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    # Diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for p in ptc_sorted:
        ax.scatter(p["mu_sample"], p["var_sample"], s=8, alpha=0.5, label=f"ISO {p['iso']} (K={p['k_dn']:.3f})")
    ax.set_title(f"PTC Flat-Field ({zoom_label})")
    ax.set_xlabel("Signal mu (DN)")
    ax.set_ylabel("Temporal Var (DN^2)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(ptc_isos, ptc_k, "o-", label="Measured K")
    iso_grid = np.linspace(ptc_isos.min(), ptc_isos.max(), 100)
    ax.plot(iso_grid, k_slope * iso_grid + k_int, "--", label=f"Fit: {k_slope:.2e}*ISO+{k_int:.3f}")
    ax.set_title("System Gain K(ISO)")
    ax.set_xlabel("ISO")
    ax.set_ylabel("K (DN / e-)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.loglog(d_k, d_sr, "o-", label=f"Read sigma_r (a={sr_a:.2f})")
    ax.loglog(d_k, d_srow, "s-", label=f"Row sigma_row (a={srow_a:.2f})")
    k_grid = np.geomspace(d_k.min(), d_k.max(), 50)
    ax.loglog(k_grid, np.exp(sr_b) * (k_grid ** sr_a), "--", alpha=0.7)
    ax.loglog(k_grid, np.exp(srow_b) * (k_grid ** srow_a), "--", alpha=0.7)
    ax.set_title(f"ELD Log-Log Fit (lambda={lam_med:.2f})")
    ax.set_xlabel("K (DN / e-)")
    ax.set_ylabel("Noise std (DN)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_plot, dpi=130)
    plt.close(fig)
    return profile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("local_data/raw_datasets"))
    parser.add_argument("--zoom", type=str, default="1.0", help="Zoom label e.g. 1.0 or 2.1")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-plot", type=Path, default=None)
    args = parser.parse_args()

    out_json = args.out_json or Path(f"manifests/hp3_eld_noise_profile_{args.zoom}x.json")
    out_plot = args.out_plot or Path(f"reports/phase1_eld_calibration_{args.zoom}x.png")

    dark_pat = re.compile(rf"^calib_dark_iso\d+_cam\d+_{re.escape(args.zoom)}x_")
    ptc_pat = re.compile(rf"^calib_ptc_iso\d+_cam\d+_{re.escape(args.zoom)}x_")

    dark_dirs = sorted([d for d in args.raw_dir.iterdir() if d.is_dir() and dark_pat.match(d.name)])
    ptc_dirs = sorted([d for d in args.raw_dir.iterdir() if d.is_dir() and ptc_pat.match(d.name)])

    if not dark_dirs or not ptc_dirs:
        print(f"[ERROR] Missing sweeps for zoom={args.zoom}x in {args.raw_dir}: dark={len(dark_dirs)}, ptc={len(ptc_dirs)}")
        return 1

    print(f"Found {len(dark_dirs)} dark bursts, {len(ptc_dirs)} PTC bursts for {args.zoom}x")
    dark_results = [analyze_dark_burst(d) for d in dark_dirs]
    bl_ref = dark_results[0]["black_level_dn"]
    ptc_results = [analyze_ptc_burst(d, bl_override=bl_ref) for d in ptc_dirs]

    profile = fit_eld_profile(dark_results, ptc_results, f"{args.zoom}x", out_json, out_plot)
    print(f"[OK] Saved ELD profile: {out_json}")
    print(f"[OK] Saved diagnostic plot: {out_plot}")
    print(f"     K(ISO) = {profile['k_linear_dn']['slope']:.3e} * ISO + {profile['k_linear_dn']['intercept']:.4f} DN/e-")
    print(f"     tukey_lambda = {profile['tukey_lambda_median']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
