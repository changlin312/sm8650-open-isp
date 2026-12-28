#!/usr/bin/env python3
"""Export JDD-HP3-v1 to static FP32 ONNX ([1,4,256,256] -> [1,3,512,512])
and build 4 real held-out HP3 test tile refs for QNN W8A16 verification.

Can also run with --dummy to quickly export an untrained model for the
early SM8650 HTP v75 latency / op-compatibility gate.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.jdd_v1 import JDDNetV1
from eld.noise_synth import HP3ELDNoiseSynthesizer
from raw_io import load_dng_frame, pack_bayer_4ch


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "research" / "configs" / "phase1_default.yaml")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "jdd_hp3_v1" / "jdd_hp3_v1_best.pth")
    parser.add_argument("--dummy", action="store_true", help="Use untrained JDDNetV1 for early HTP latency gate")
    parser.add_argument("--head-ch", type=int, default=48)
    parser.add_argument("--num-head-blocks", type=int, default=4)
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--onnx-out", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "jdd_hp3_v1" / "jdd_hp3_v1_256.onnx")
    parser.add_argument("--calib-root", type=Path, default=REPO_ROOT / "local_data" / "qnn_calib" / "jdd_hp3_v1")
    parser.add_argument("--layout", choices=["NCHW", "NHWC"], default="NCHW")
    parser.add_argument("--inp-scale", type=float, default=256.0)
    args = parser.parse_args()

    if args.dummy:
        net = JDDNetV1(head_ch=args.head_ch, num_head_blocks=args.num_head_blocks).cpu().float().eval()
        print(f"[INFO] Export mode=DUMMY | head_ch={args.head_ch} head_blocks={args.num_head_blocks}")
    else:
        ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            h_ch = int(ckpt.get("head_ch", args.head_ch))
            h_blk = int(ckpt.get("num_head_blocks", args.num_head_blocks))
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        else:
            h_ch, h_blk, sd = args.head_ch, args.num_head_blocks, ckpt
        net = JDDNetV1(head_ch=h_ch, num_head_blocks=h_blk).cpu().float().eval()
        net.load_state_dict(sd, strict=True)
        print(f"[INFO] Export mode=TRAINED | ckpt={args.ckpt.name} | head_ch={h_ch} head_blocks={h_blk}")

    n_params = sum(p.numel() for p in net.parameters())
    print(f"[INFO] JDDNetV1 params={n_params:,}")

    args.onnx_out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)
    kw: dict[str, object] = {
        "export_params": True,
        "opset_version": 13,
        "do_constant_folding": True,
        "input_names": ["input_rggb"],
        "output_names": ["output_rgb"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(net, dummy, str(args.onnx_out), **kw)
    print(f"[OK] Exported static FP32 ONNX: {args.onnx_out} ({args.onnx_out.stat().st_size:,} bytes)")

    # Build 4 held-out real HP3 test inputs & PyTorch FP32 [1, 3, 512, 512] refs
    synth = HP3ELDNoiseSynthesizer.from_json(args.profile)
    test_dir = args.calib_root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p1_out = REPO_ROOT / cfg["paths"]["output_dir"]
    p1_summary = {
        str(r["scene"]): r
        for r in json.loads((p1_out / "phase1_summary.json").read_text(encoding="utf-8"))
    }

    test_coord = (560, 880)
    test_paths: list[Path] = []
    test_meta: list[dict[str, object]] = []
    for sc in cfg["scenes"]:
        name = sc["name"]
        dng_path = p1_out / name / "02_hdrplus_physical.dng"
        bayer, fm = load_dng_frame(dng_path)
        rggb = bayer_01_to_rggb_chw(bayer, fm.cfa)
        s_row = p1_summary[name]
        iso = float(s_row["iso"])
        n_eff = float(s_row["n_eff"])

        ty, tx = test_coord
        tcrop = np.clip(rggb[:, ty : ty + 256, tx : tx + 256], 0.0, 1.0)
        t_lin = torch.from_numpy(tcrop).unsqueeze(0)
        t_in = synth.ksigma_transform(t_lin, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale
        with torch.no_grad():
            t_out_k = net(t_in)
        t_out_lin = synth.ksigma_transform(t_out_k / args.inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)

        raw_in = test_dir / f"test_{name}.raw"
        arr = t_in.numpy().astype(np.float32)
        if args.layout == "NHWC":
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        else:
            arr = np.ascontiguousarray(arr)
        arr.tofile(str(raw_in))

        ref_k_npy = test_dir / f"ref_k_{name}.npy"
        ref_lin_npy = test_dir / f"ref_lin_{name}.npy"
        np.save(ref_k_npy, t_out_k.numpy().astype(np.float32))
        np.save(ref_lin_npy, t_out_lin.numpy().astype(np.float32))

        test_paths.append(raw_in)
        test_meta.append({
            "scene": name,
            "iso": iso,
            "n_eff": n_eff,
            "inp_scale": args.inp_scale,
            "layout": args.layout,
            "raw_in": str(raw_in),
            "ref_k_npy": str(ref_k_npy),
            "ref_lin_npy": str(ref_lin_npy),
        })

    test_list = args.calib_root / "test_list.txt"
    test_list.write_text("\n".join(str(p).replace("\\", "/") for p in test_paths) + "\n", encoding="utf-8")
    meta_path = args.calib_root / "test_meta.json"
    meta_path.write_text(json.dumps(test_meta, indent=2), encoding="utf-8")
    print(f"[OK] Saved 4 real test tensors & refs: {test_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
