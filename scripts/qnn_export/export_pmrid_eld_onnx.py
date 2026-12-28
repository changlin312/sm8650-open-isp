#!/usr/bin/env python3
"""Export PMRID_HP3_ELD v1 to static FP32 ONNX and build real HP3 QNN calibration/test tensors.

Outputs (git-ignored under local_data/):
  - local_data/checkpoints/pmrid_hp3_eld/pmrid_hp3_eld_v1_256.onnx
  - local_data/qnn_calib/pmrid_eld_v1/calib/*.raw + calib_list.txt (32 real HP3 tiles)
  - local_data/qnn_calib/pmrid_eld_v1/test/*.raw + test_list.txt + test_meta.json (4 held-out real tiles)
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eld.noise_synth import HP3ELDNoiseSynthesizer
from raw_io import load_dng_frame, pack_bayer_4ch


def load_pmrid_cpu(pmrid_meg_dir: Path, ckpt_path: Path, arch: str = "v1") -> torch.nn.Module:
    if arch == "v2":
        from denoisers.pmrid_v2 import PMRIDv2Network
        net = PMRIDv2Network().cpu().float()
    else:
        net_py = pmrid_meg_dir / "models" / "net_torch.py"
        spec = importlib.util.spec_from_file_location("pmrid_net_torch", str(net_py))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.Network().cpu().float()
    state = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    torch_state = {
        k: (torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v)
        for k, v in state.items()
    }
    net.load_state_dict(torch_state, strict=True)
    net.eval()
    return net


def bayer_01_to_rggb_chw(bayer: np.ndarray, cfa: str) -> np.ndarray:
    if cfa == "GBRG":
        rggb_bayer = np.ascontiguousarray(bayer[::-1, :])
    elif cfa == "BGGR":
        rggb_bayer = np.ascontiguousarray(bayer[::-1, ::-1])
    elif cfa == "GRBG":
        rggb_bayer = np.ascontiguousarray(bayer[:, ::-1])
    else:
        rggb_bayer = np.ascontiguousarray(bayer)
    return np.ascontiguousarray(pack_bayer_4ch(rggb_bayer, "RGGB").transpose(2, 0, 1).astype(np.float32))


def save_raw(t_nchw: torch.Tensor, path: Path, layout: str) -> None:
    arr = t_nchw.detach().cpu().numpy().astype(np.float32)
    if layout == "NHWC":
        arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
    else:
        arr = np.ascontiguousarray(arr)
    arr.tofile(str(path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "research" / "configs" / "phase1_default.yaml")
    parser.add_argument("--pmrid-repo", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "repos" / "PMRID-MegEngine")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_eld" / "pmrid_hp3_eld_v1_best.pth")
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--gt-train-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "hp3_clean_gt_v1" / "train")
    parser.add_argument("--onnx-out", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_eld" / "pmrid_hp3_eld_v1_256.onnx")
    parser.add_argument("--calib-root", type=Path, default=REPO_ROOT / "local_data" / "qnn_calib" / "pmrid_eld_v1")
    parser.add_argument("--arch", choices=["v1", "v2"], default="v1")
    parser.add_argument("--layout", choices=["NHWC", "NCHW"], default="NHWC")
    parser.add_argument("--inp-scale", type=float, default=256.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-onnx", action="store_true", help="Only regenerate .raw calibration/test tensors")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    net = load_pmrid_cpu(args.pmrid_repo, args.ckpt, arch=args.arch)
    synth = HP3ELDNoiseSynthesizer.from_json(args.profile)

    if not args.skip_onnx:
        args.onnx_out.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)
        export_kwargs: dict[str, object] = {
            "export_params": True,
            "opset_version": 13,
            "do_constant_folding": True,
            "input_names": ["input_rggb"],
            "output_names": ["output_rggb"],
        }
        sig = inspect.signature(torch.onnx.export)
        if "dynamo" in sig.parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(net, dummy, str(args.onnx_out), **export_kwargs)
        print(f"[OK] Exported static FP32 ONNX: {args.onnx_out} ({args.onnx_out.stat().st_size:,} bytes)")

    calib_dir = args.calib_root / "calib"
    test_dir = args.calib_root / "test"
    calib_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p1_out = REPO_ROOT / cfg["paths"]["output_dir"]
    p1_summary = {
        str(r["scene"]): r
        for r in json.loads((p1_out / "phase1_summary.json").read_text(encoding="utf-8"))
    }

    calib_paths: list[Path] = []
    test_meta: list[dict[str, object]] = []
    test_paths: list[Path] = []

    # 1. 16 real HDR+-merged calibration tiles + 4 held-out test tiles from the 4 real scenes
    calib_coords = [(128, 128), (128, 1200), (900, 128), (900, 1200)]
    test_coord = (560, 880)  # center detail/shadow mix, distinct from calib coords

    for sc in cfg["scenes"]:
        name = sc["name"]
        dng_path = p1_out / name / "02_hdrplus_physical.dng"
        bayer, fm = load_dng_frame(dng_path)
        rggb = bayer_01_to_rggb_chw(bayer, fm.cfa)
        s_row = p1_summary[name]
        iso = float(s_row["iso"])
        n_eff = float(s_row["n_eff"])

        for idx, (y0, x0) in enumerate(calib_coords):
            crop = np.clip(rggb[:, y0 : y0 + 256, x0 : x0 + 256], 0.0, 1.0)
            t_lin = torch.from_numpy(crop).unsqueeze(0)
            t_in = synth.ksigma_transform(t_lin, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale
            p = calib_dir / f"real_{name}_{idx:02d}.raw"
            save_raw(t_in, p, args.layout)
            calib_paths.append(p)

        # Held-out test tile + PyTorch FP32 reference
        ty, tx = test_coord
        tcrop = np.clip(rggb[:, ty : ty + 256, tx : tx + 256], 0.0, 1.0)
        t_lin = torch.from_numpy(tcrop).unsqueeze(0)
        t_in = synth.ksigma_transform(t_lin, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale
        with torch.no_grad():
            t_out_k = net(t_in)
            t_out_lin = synth.ksigma_transform(t_out_k / args.inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)

        tp = test_dir / f"test_{name}.raw"
        save_raw(t_in, tp, args.layout)
        test_paths.append(tp)

        ref_k_path = test_dir / f"ref_k_{name}.npy"
        ref_lin_path = test_dir / f"ref_lin_{name}.npy"
        np.save(ref_k_path, t_out_k.numpy().astype(np.float32))
        np.save(ref_lin_path, t_out_lin.numpy().astype(np.float32))
        test_meta.append({
            "scene": name,
            "iso": iso,
            "n_eff": n_eff,
            "layout": args.layout,
            "inp_scale": args.inp_scale,
            "input_raw": str(tp.resolve()),
            "ref_k_npy": str(ref_k_path.resolve()),
            "ref_lin_npy": str(ref_lin_path.resolve()),
            "in_min": round(float(t_in.min()), 4),
            "in_max": round(float(t_in.max()), 4),
            "out_k_min": round(float(t_out_k.min()), 4),
            "out_k_max": round(float(t_out_k.max()), 4),
        })

    # 2. 16 synthesized HP3 ELD calibration tiles across ISO 400..6400 & n_eff 1.0..6.5
    gt_files = sorted(args.gt_train_dir.glob("*.npy"))
    isos = [400.0, 800.0, 1600.0, 3200.0, 6400.0]
    neffs = [1.0, 4.0, 6.5]
    for i in range(16):
        gf = gt_files[i % len(gt_files)]
        arr = np.load(str(gf)).astype(np.float32)
        _, h, w = arr.shape
        y0 = random.randint(0, max(0, h - 256))
        x0 = random.randint(0, max(0, w - 256))
        gain = random.uniform(0.6, 2.2)  # include brighter midtones/highlights for W8A16 range calibration
        crop = np.clip(arr[:, y0 : y0 + 256, x0 : x0 + 256] * gain, 0.0, 0.98)
        t_clean = torch.from_numpy(crop).unsqueeze(0)
        iso = isos[i % len(isos)]
        n_eff = neffs[i % len(neffs)]
        t_noisy = synth.add_noise(t_clean, iso=iso, n_eff=n_eff)
        t_in = synth.ksigma_transform(t_noisy, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale
        p = calib_dir / f"synth_iso{int(iso)}_n{n_eff:.1f}_{i:02d}.raw"
        save_raw(t_in, p, args.layout)
        calib_paths.append(p)

    # Write QNN input_list files (use forward slashes for QAIRT robustness on Windows)
    calib_list = args.calib_root / "calib_list.txt"
    calib_list.write_text("\n".join(str(p.resolve()).replace("\\", "/") for p in calib_paths) + "\n", encoding="utf-8")

    test_list = args.calib_root / "test_list.txt"
    test_list.write_text("\n".join(str(p.resolve()).replace("\\", "/") for p in test_paths) + "\n", encoding="utf-8")

    meta_path = args.calib_root / "test_meta.json"
    meta_path.write_text(json.dumps(test_meta, indent=2), encoding="utf-8")

    # Summary range check across calibration tensors
    all_mins, all_maxs = [], []
    for p in calib_paths:
        a = np.fromfile(str(p), dtype=np.float32)
        all_mins.append(float(a.min()))
        all_maxs.append(float(a.max()))
    print(f"[OK] Generated {len(calib_paths)} calibration .raw tiles ({args.layout}): range [{min(all_mins):.2f}, {max(all_maxs):.2f}]")
    print(f"[OK] Generated {len(test_paths)} held-out test .raw tiles + FP32 refs -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
