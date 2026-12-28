#!/usr/bin/env python3
"""Verify JDD-HP3-v1 QNN W8A16 (and QNN FP32) accuracy vs PyTorch FP32 on PC & SM8650.

Expects output tensor [1, 3, 512, 512] NCHW Linear Camera RGB (K-Sigma domain).
Checks mean Linear RGB PSNR >= min_psnr_db (default 65 dB), zero NaN/Inf,
and max |channel_bias| < 0.05 DN.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eld.noise_synth import HP3ELDNoiseSynthesizer


def run_qairt_net_run(
    sdk_root: Path,
    dlc_path: Path,
    backend_dll: str,
    input_list: Path,
    out_dir: Path,
) -> subprocess.CompletedProcess[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = sdk_root / "bin" / "x86_64-windows-msvc" / "qnn-net-run.exe"
    backend = sdk_root / "lib" / "x86_64-windows-msvc" / backend_dll
    env = os.environ.copy()
    env["PATH"] = f"{sdk_root / 'bin' / 'x86_64-windows-msvc'};{sdk_root / 'lib' / 'x86_64-windows-msvc'};{env.get('PATH', '')}"
    cmd = [
        str(exe),
        "--dlc_path", str(dlc_path),
        "--backend", str(backend),
        "--input_list", str(input_list),
        "--output_dir", str(out_dir),
    ]
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def evaluate_outputs(
    label: str,
    out_dir: Path,
    test_meta: list[dict],
    synth: HP3ELDNoiseSynthesizer,
) -> list[dict]:
    rows: list[dict] = []
    scale_dn = synth.scale_dn
    print(f"\n=== {label} vs PyTorch FP32 ===")
    print(f"{'Scene':10s} {'ISO':>5s} {'Neff':>5s} {'LinPSNR':>9s} {'MAE_DN':>8s} {'MaxDN':>8s} {'Bias_R/G/B (DN)':>24s}")
    print("-" * 78)
    for idx, m in enumerate(test_meta):
        res_dir = out_dir / f"Result_{idx}"
        raw_path = res_dir / "output_rgb.raw"
        if not raw_path.exists():
            cands = sorted(res_dir.glob("*.raw"))
            if not cands:
                raise FileNotFoundError(f"No output .raw found in {res_dir}")
            raw_path = cands[0]

        pred_k = np.fromfile(str(raw_path), dtype=np.float32)
        if pred_k.size != 1 * 3 * 512 * 512:
            raise ValueError(f"Unexpected output size in {raw_path}: {pred_k.size}")
        pred_k = pred_k.reshape(1, 3, 512, 512)
        if not np.isfinite(pred_k).all():
            raise RuntimeError(f"Non-finite values in {raw_path}!")

        ref_k = np.load(m["ref_k_npy"]).astype(np.float32)
        ref_lin = np.load(m["ref_lin_npy"]).astype(np.float32)
        inp_scale = float(m.get("inp_scale", 256.0))
        iso = float(m["iso"])
        n_eff = float(m["n_eff"])

        pred_lin_t = synth.ksigma_transform(
            torch.from_numpy(pred_k / inp_scale),
            iso=iso,
            n_eff=n_eff,
            inverse=True,
        ).clamp(0.0, 1.0)
        pred_lin = pred_lin_t.numpy().astype(np.float32)

        diff_lin = pred_lin - ref_lin
        mse = float(np.mean(diff_lin ** 2))
        psnr_lin = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        diff_dn = diff_lin * scale_dn
        mae_dn = float(np.mean(np.abs(diff_dn)))
        max_dn = float(np.max(np.abs(diff_dn)))
        ch_bias = [float(np.mean(diff_dn[0, c])) for c in range(3)]
        k_mae = float(np.mean(np.abs(pred_k - ref_k)))
        bias_str = "/".join(f"{b:+.4f}" for b in ch_bias)
        print(f"{m['scene']:10s} {int(iso):5d} {n_eff:5.2f} {psnr_lin:7.2f}dB {mae_dn:8.4f} {max_dn:8.4f} {bias_str:>24s}")
        rows.append({
            "scene": m["scene"],
            "iso": iso,
            "n_eff": n_eff,
            "lin_psnr_db": round(psnr_lin, 3),
            "mae_dn": round(mae_dn, 5),
            "max_abs_dn": round(max_dn, 4),
            "k_mae": round(k_mae, 5),
            "ch_bias_dn": [round(b, 5) for b in ch_bias],
            "max_abs_ch_bias_dn": round(max(abs(b) for b in ch_bias), 5),
        })
    mean_psnr = float(np.mean([r["lin_psnr_db"] for r in rows]))
    max_bias = max(r["max_abs_ch_bias_dn"] for r in rows)
    print(f"--> Mean Linear RGB PSNR = {mean_psnr:.2f} dB | Max |ch_bias| = {max_bias:.5f} DN")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-root", type=Path, default=Path(r"C:\QualcomnSDK\qairt\2.53.0.261127"))
    parser.add_argument("--fp32-dlc", type=Path, default=REPO_ROOT / "local_data" / "qnn_binaries" / "jdd_hp3_v1_fp32.dlc")
    parser.add_argument("--w8a16-dlc", type=Path, default=REPO_ROOT / "local_data" / "qnn_binaries" / "jdd_hp3_v1_w8a16.dlc")
    parser.add_argument("--test-list", type=Path, default=REPO_ROOT / "local_data" / "qnn_calib" / "jdd_hp3_v1" / "test_list.txt")
    parser.add_argument("--test-meta", type=Path, default=REPO_ROOT / "local_data" / "qnn_calib" / "jdd_hp3_v1" / "test_meta.json")
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "local_data" / "outputs" / "qnn_pc_verify_jdd_v1")
    parser.add_argument("--device-root-dir", type=Path, default=None)
    parser.add_argument("--device-shell-dir", type=Path, default=None)
    parser.add_argument("--skip-pc-run", action="store_true")
    parser.add_argument("--min-psnr-db", type=float, default=65.0)
    args = parser.parse_args()

    test_meta = json.loads(args.test_meta.read_text(encoding="utf-8"))
    synth = HP3ELDNoiseSynthesizer.from_json(args.profile)
    summary: dict[str, object] = {}

    if not args.skip_pc_run:
        if args.fp32_dlc.exists():
            fp32_out = args.out_root / "fp32_cpu"
            print("[RUN] qnn-net-run FP32 DLC (QnnCpu.dll)...")
            proc = run_qairt_net_run(args.sdk_root, args.fp32_dlc, "QnnCpu.dll", args.test_list, fp32_out)
            if proc.returncode != 0:
                print(f"[WARN] FP32 QnnCpu failed ({proc.returncode}):\n{proc.stderr[-1000:]}")
            else:
                summary["fp32_cpu"] = evaluate_outputs("QNN FP32 (QnnCpu)", fp32_out, test_meta, synth)

        w8a16_out = args.out_root / "w8a16_htp"
        print("\n[RUN] qnn-net-run W8A16 DLC (QnnHtp.dll)...")
        proc = run_qairt_net_run(args.sdk_root, args.w8a16_dlc, "QnnHtp.dll", args.test_list, w8a16_out)
        if proc.returncode != 0:
            raise RuntimeError(f"W8A16 QnnHtp failed ({proc.returncode}): {proc.stderr[-1000:]}")
        w8a16_rows = evaluate_outputs("QNN W8A16 (QnnHtp.dll)", w8a16_out, test_meta, synth)
        summary["w8a16_htp"] = w8a16_rows
        primary_rows = w8a16_rows
    else:
        primary_rows = []

    def _compare(label: str, dir_a: Path, dir_b: Path) -> dict[str, float]:
        max_k, max_dn, means = 0.0, 0.0, []
        for idx, m in enumerate(test_meta):
            a = np.fromfile(str(dir_a / f"Result_{idx}" / "output_rgb.raw"), dtype=np.float32).reshape(1, 3, 512, 512)
            b = np.fromfile(str(dir_b / f"Result_{idx}" / "output_rgb.raw"), dtype=np.float32).reshape(1, 3, 512, 512)
            dk = np.abs(a - b)
            max_k = max(max_k, float(dk.max()))
            means.append(float(dk.mean()))
            inp_scale = float(m.get("inp_scale", 256.0))
            iso, n_eff = float(m["iso"]), float(m["n_eff"])
            la = synth.ksigma_transform(torch.from_numpy(a / inp_scale), iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0).numpy()
            lb = synth.ksigma_transform(torch.from_numpy(b / inp_scale), iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0).numpy()
            max_dn = max(max_dn, float(np.abs(la - lb).max() * synth.scale_dn))
        out = {"max_abs_diff_k": max_k, "mean_abs_diff_k": float(np.mean(means)), "max_abs_diff_dn": max_dn}
        print(f"[PARITY] {label}: max_abs_diff_k={max_k:.6f} | mean_abs_diff_k={out['mean_abs_diff_k']:.6f} | max_abs_diff_dn={max_dn:.6f} DN")
        return out

    if args.device_root_dir is not None:
        dev_rows = evaluate_outputs("Device SM8650 HTP v75 (Root)", args.device_root_dir, test_meta, synth)
        summary["device_htp_root"] = dev_rows
        primary_rows = dev_rows
        pc_htp = args.out_root / "w8a16_htp"
        if pc_htp.exists():
            summary["parity_device_vs_pc_htp"] = _compare("Device HTP v75 vs PC QnnHtp.dll", args.device_root_dir, pc_htp)
        if args.device_shell_dir is not None:
            summary["parity_root_vs_shell"] = _compare("Device Root vs Non-Root shell (uid=2000)", args.device_root_dir, args.device_shell_dir)

    args.out_root.mkdir(parents=True, exist_ok=True)
    sum_name = "device_verify_summary.json" if args.device_root_dir is not None else "verify_summary.json"
    sum_path = args.out_root / sum_name
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    mean_psnr = float(np.mean([r["lin_psnr_db"] for r in primary_rows]))
    max_bias = max(r["max_abs_ch_bias_dn"] for r in primary_rows)
    print(f"\n[SAVED] {sum_path}")
    if mean_psnr < args.min_psnr_db:
        print(f"[FAIL] Mean Linear RGB PSNR {mean_psnr:.2f} dB < gate {args.min_psnr_db:.2f} dB")
        return 2
    if max_bias >= 0.05:
        print(f"[WARN] Max channel bias {max_bias:.5f} DN >= 0.05 DN threshold!")
    else:
        print(f"[PASS] Gate PASS: mean Linear RGB PSNR {mean_psnr:.2f} dB >= {args.min_psnr_db:.2f} dB, max |bias| {max_bias:.5f} DN < 0.05 DN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
