#!/usr/bin/env python3
"""Export VideoDenoiseNetV1 (dummy or trained) to static FP32 ONNX
and generate synthetic HLG10 multi-input calibration tensors for QAIRT.

I/O contract:
  input_curr : [1, 12, 540, 960] NCHW float32
  input_prev : [1, 12, 540, 960] NCHW float32
  output_curr: [1, 12, 540, 960] NCHW float32
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.video_denoise_v1 import VideoDenoiseNetV1, estimate_macs


def generate_calib_pairs(
    calib_dir: Path, h: int, w: int, num_pairs: int = 4, layout: str = "NCHW"
) -> Path:
    """Create realistic synthetic HLG10 pairs with slight motion + noise."""
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    lines: list[str] = []
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    for i in range(num_pairs):
        # Smooth multi-frequency HLG10-like scene content in [0.02, 0.95]
        base = (
            0.10
            + 0.35 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * (1 + i) + 0.3 * yy)))
            + 0.30 * (0.5 + 0.5 * np.cos(2.0 * np.pi * (yy * (1 + (i % 2)) - 0.2 * xx)))
            + 0.15 * np.exp(-((xx - 0.25 * (i + 1)) ** 2 + (yy - 0.5) ** 2) / 0.08)
        ).astype(np.float32)

        prev_arr = np.empty((1, 12, h, w), dtype=np.float32)
        curr_arr = np.empty((1, 12, h, w), dtype=np.float32)
        shift_x = 1 + (i % 2)
        shift_y = i % 2
        shifted = np.roll(np.roll(base, shift=shift_y, axis=0), shift=shift_x, axis=1)

        # Vary channel gains slightly to mimic R/G/B HLG10 distributions
        gains = [1.0, 0.95, 0.88] * 4
        sigma = 0.015 + 0.015 * i
        for c in range(12):
            g = gains[c]
            p_c = np.clip(base * g + rng.normal(0.0, sigma * 0.5, (h, w)).astype(np.float32), 0.02, 0.95)
            c_c = np.clip(shifted * g + rng.normal(0.0, sigma, (h, w)).astype(np.float32), 0.02, 0.95)
            prev_arr[0, c] = p_c
            curr_arr[0, c] = c_c

        if layout.upper() == "NHWC":
            curr_save = np.ascontiguousarray(curr_arr.transpose(0, 2, 3, 1))
            prev_save = np.ascontiguousarray(prev_arr.transpose(0, 2, 3, 1))
        else:
            curr_save = np.ascontiguousarray(curr_arr)
            prev_save = np.ascontiguousarray(prev_arr)

        curr_path = calib_dir / f"calib_curr_{i}.raw"
        prev_path = calib_dir / f"calib_prev_{i}.raw"
        curr_save.tofile(str(curr_path))
        prev_save.tofile(str(prev_path))

        c_fwd = str(curr_path).replace("\\", "/")
        p_fwd = str(prev_path).replace("\\", "/")
        lines.append(f"input_curr:={c_fwd} input_prev:={p_fwd}")

    list_path = calib_dir / "calib_list.txt"
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return list_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=str, default="16,32,64")
    parser.add_argument("--mid-blocks", type=int, default=2)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--model-name", type=str, default="video_denoise_v1_c16")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--residual-mode", action="store_true")
    parser.add_argument("--max-delta", type=float, default=0.15)
    parser.add_argument("--onnx-out", type=Path, default=None)
    parser.add_argument("--calib-dir", type=Path, default=REPO_ROOT / "local_data" / "qnn_calib" / "video_denoise_v1")
    parser.add_argument("--calib-layout", choices=["NCHW", "NHWC"], default="NCHW")
    parser.add_argument("--skip-calib", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ch = tuple(int(x.strip()) for x in args.channels.split(","))
    res_mode = args.residual_mode
    max_delta = args.max_delta
    mid_blocks = args.mid_blocks
    sd = None
    if args.ckpt is not None:
        ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
        if isinstance(ck, dict) and "state_dict" in ck:
            ch = tuple(int(x) for x in ck.get("channels", ch))
            mid_blocks = int(ck.get("num_mid_blocks", mid_blocks))
            res_mode = bool(ck.get("residual_mode", res_mode))
            max_delta = float(ck.get("max_delta", max_delta))
            sd = ck["state_dict"]
        else:
            sd = ck

    onnx_out = args.onnx_out or (
        REPO_ROOT / "local_data" / "checkpoints" / "video_denoise_v1" / f"{args.model_name}.onnx"
    )
    onnx_out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    net = VideoDenoiseNetV1(
        in_ch=12,
        channels=ch,
        num_mid_blocks=mid_blocks,
        residual_mode=res_mode,
        max_delta=max_delta,
    ).cpu().float().eval()
    if sd is not None:
        net.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in net.parameters())
    macs = estimate_macs(net, h=args.height, w=args.width)
    mode_tag = f"TRAINED({args.ckpt.name})" if args.ckpt else "DUMMY"
    print(
        f"[INFO] {args.model_name} [{mode_tag}] | channels={ch} mid_blocks={mid_blocks} "
        f"res={res_mode}(D={max_delta}) | params={n_params:,} | GMACs={macs / 1e9:.3f}"
    )

    dummy_curr = torch.rand(1, 12, args.height, args.width, dtype=torch.float32) * 0.9 + 0.05
    dummy_prev = torch.rand(1, 12, args.height, args.width, dtype=torch.float32) * 0.9 + 0.05

    kw: dict[str, object] = {
        "export_params": True,
        "opset_version": 13,
        "do_constant_folding": True,
        "input_names": ["input_curr", "input_prev"],
        "output_names": ["output_curr"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(net, (dummy_curr, dummy_prev), str(onnx_out), **kw)
    print(f"[OK] Exported ONNX: {onnx_out} ({onnx_out.stat().st_size:,} bytes)")

    if not args.skip_calib:
        list_path = generate_calib_pairs(args.calib_dir, args.height, args.width, num_pairs=4, layout=args.calib_layout)
        print(f"[OK] Generated {args.calib_layout} calibration list: {list_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
