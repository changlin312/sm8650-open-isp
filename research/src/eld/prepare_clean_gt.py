#!/usr/bin/env python3
"""Build lossless float32 HDR+-merged clean GT cache for PMRID HP3 ELD fine-tuning.

Uses the 7 verified indoor natural gt100 bursts (6 train + 1 val) and explicitly
excludes the 3 backlit computer screen captures (193701, 193715, 193721).

Outputs canonical RGGB (4, H/2, W/2) float32 .npy arrays + metadata.json in:
    local_data/raw_datasets/hp3_clean_gt_v1/{train,val}/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hdrplus_merge import hdrplus_wiener_merge
from raw_io import load_burst, pack_bayer_4ch, unpack_bayer_4ch

TRAIN_BURSTS = [
    "gt100_cam0_1.0x_20261221_193454",
    "gt100_cam0_1.0x_20261221_193518",
    "gt100_cam0_1.0x_20261221_193532",
    "gt100_cam0_1.0x_20261221_193553",
    "gt100_cam0_1.0x_20261221_193600",
    "gt100_cam0_1.0x_20261221_193631",
]

VAL_BURSTS = [
    "gt100_cam0_1.0x_20261221_193652",
]

EXCLUDED_SCREEN_BURSTS = [
    "gt100_cam0_1.0x_20261221_193701",
    "gt100_cam0_1.0x_20261221_193715",
    "gt100_cam0_1.0x_20261221_193721",
]


def to_canonical_rggb_4ch(merged_4ch: np.ndarray, cfa: str) -> np.ndarray:
    """Convert merged 4-ch linear [0, 1] array from source CFA to canonical RGGB (4, H2, W2)."""
    bayer = unpack_bayer_4ch(merged_4ch, cfa)
    if cfa == "GBRG":
        rggb_bayer = np.ascontiguousarray(bayer[::-1, :])
    elif cfa == "BGGR":
        rggb_bayer = np.ascontiguousarray(bayer[::-1, ::-1])
    elif cfa == "GRBG":
        rggb_bayer = np.ascontiguousarray(bayer[:, ::-1])
    elif cfa == "RGGB":
        rggb_bayer = np.ascontiguousarray(bayer)
    else:
        raise ValueError(f"Unsupported CFA: {cfa}")
    rggb_hwc = pack_bayer_4ch(rggb_bayer, "RGGB")
    return np.ascontiguousarray(rggb_hwc.transpose(2, 0, 1).astype(np.float32))


def process_split(
    split_name: str,
    burst_names: list[str],
    raw_root: Path,
    out_root: Path,
    use_cuda: bool = True,
) -> list[dict[str, object]]:
    split_dir = out_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    for name in burst_names:
        bdir = raw_root / name
        if not bdir.exists():
            raise FileNotFoundError(f"Missing burst directory: {bdir}")
        t0 = time.perf_counter()
        frames, metas, _ = load_burst(bdir)
        m0 = metas[0]
        cfa = m0.cfa
        frames_4ch = [pack_bayer_4ch(f, cfa) for f in frames]
        merged_4ch, n_eff = hdrplus_wiener_merge(
            frames_4ch,
            m0.noise_profile,
            white_minus_black=m0.white_level - float(np.mean(m0.black_level)),
            use_cuda=use_cuda,
        )
        rggb_chw = to_canonical_rggb_4ch(merged_4ch, cfa)
        assert np.isfinite(rggb_chw).all(), f"Non-finite values in {name}"
        rggb_chw = np.clip(rggb_chw, 0.0, 1.0)

        out_path = split_dir / f"{name}.npy"
        np.save(out_path, rggb_chw)
        dt = time.perf_counter() - t0
        iso_eff = float(m0.iso) / max(1.0, n_eff)
        rec = {
            "name": name,
            "split": split_name,
            "source_cfa": cfa,
            "canonical_cfa": "RGGB",
            "n_frames": len(frames),
            "iso": int(m0.iso),
            "exposure_ns": int(m0.exposure_ns),
            "n_eff": round(float(n_eff), 3),
            "iso_eff": round(iso_eff, 2),
            "shape": list(rggb_chw.shape),
            "min": round(float(rggb_chw.min()), 6),
            "mean": round(float(rggb_chw.mean()), 6),
            "max": round(float(rggb_chw.max()), 6),
            "file": str(out_path.relative_to(out_root).as_posix()),
            "elapsed_s": round(dt, 2),
        }
        records.append(rec)
        print(
            f"[{split_name:5s}] {name} | shape={tuple(rggb_chw.shape)} | ISO={m0.iso} -> "
            f"Neff={n_eff:.2f} (ISO_eff={iso_eff:.1f}) | mean={rec['mean']:.4f} | {dt:.1f}s"
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("local_data/raw_datasets"))
    parser.add_argument("--out-root", type=Path, default=Path("local_data/raw_datasets/hp3_clean_gt_v1"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    records = []
    records.extend(process_split("train", TRAIN_BURSTS, args.raw_root, args.out_root, use_cuda=not args.cpu))
    records.extend(process_split("val", VAL_BURSTS, args.raw_root, args.out_root, use_cuda=not args.cpu))

    meta = {
        "version": "v1",
        "excluded_screen_bursts": EXCLUDED_SCREEN_BURSTS,
        "train_count": len(TRAIN_BURSTS),
        "val_count": len(VAL_BURSTS),
        "items": records,
    }
    meta_path = args.out_root / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[OK] Clean GT cache ready: {args.out_root} (train={len(TRAIN_BURSTS)}, val={len(VAL_BURSTS)})")
    print(f"[OK] Metadata saved: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
