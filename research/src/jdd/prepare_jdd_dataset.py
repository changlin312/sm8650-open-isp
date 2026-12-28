#!/usr/bin/env python3
"""Prepare hybrid True Linear RGB dataset for JDD-HP3-v1 training & validation.

1. Extracts real HP3 2x2 superpixel demosaic-free Linear Camera RGB (3, 1500, 2000)
   from local_data/raw_datasets/hp3_clean_gt_v1/{train,val}/*.npy ->
   local_data/raw_datasets/jdd_gt_v1/hp3_superpixel/{train,val}/*.npy
2. Downloads DIV2K_valid_HR.zip (100 lossless 2K PNGs) and optionally
   DIV2K_train_HR.zip (800 PNGs) into local_data/raw_datasets/div2k/.
   Prints SHA-256 of downloaded archives for manifests/gt_datasets.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DIV2K_VALID_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
DIV2K_TRAIN_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_hp3_superpixel(gt_root: Path, out_root: Path) -> dict[str, list[str]]:
    summary: dict[str, list[str]] = {"train": [], "val": []}
    for split in ("train", "val"):
        src_dir = gt_root / split
        dst_dir = out_root / "hp3_superpixel" / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(src_dir.glob("*.npy"))
        for p in files:
            rggb = np.load(p).astype(np.float32)  # (4, H/2, W/2): R, Gr, Gb, B
            assert rggb.ndim == 3 and rggb.shape[0] == 4, f"Unexpected shape {rggb.shape} in {p}"
            r = rggb[0:1]
            g = 0.5 * (rggb[1:2] + rggb[2:3])
            b = rggb[3:4]
            rgb = np.clip(np.concatenate([r, g, b], axis=0), 0.0, 1.0).astype(np.float32)
            out_p = dst_dir / p.name
            np.save(out_p, rgb)
            summary[split].append(out_p.name)
            print(f"[HP3 {split:5s}] {out_p.name} shape={tuple(rgb.shape)} mean={rgb.mean():.4f}")
    return summary


def download_with_progress(url: str, dst: Path, timeout_s: int = 300) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10_000_000:
        print(f"[CACHE] Already exists: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return True
    part = dst.with_suffix(dst.suffix + ".part")
    t0 = time.perf_counter()
    print(f"[DL] {url} -> {dst}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sm8650-open-isp/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            got = 0
            last_log = t0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                now = time.perf_counter()
                if now - last_log >= 5.0:
                    speed = (got / 1e6) / max(now - t0, 1e-3)
                    pct = (100.0 * got / total) if total > 0 else 0.0
                    print(f"  ... {got / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%) @ {speed:.2f} MB/s", flush=True)
                    last_log = now
                if now - t0 > timeout_s:
                    print(f"[TIMEOUT] Exceeded {timeout_s}s after {got / 1e6:.1f} MB", flush=True)
                    return False
        part.replace(dst)
        dt = time.perf_counter() - t0
        print(f"[OK] Downloaded {dst.name}: {dst.stat().st_size / 1e6:.1f} MB in {dt:.1f}s", flush=True)
        return True
    except Exception as exc:
        print(f"[WARN] Download failed for {url}: {exc}", flush=True)
        return False


def unzip_if_needed(zip_path: Path, dst_dir: Path, expected_subdir: str) -> list[Path]:
    target = dst_dir / expected_subdir
    if not target.exists() or len(list(target.glob("*.png"))) < 10:
        print(f"[UNZIP] {zip_path.name} -> {dst_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dst_dir)
    pngs = sorted(target.glob("*.png"))
    print(f"[OK] {expected_subdir}: {len(pngs)} PNGs", flush=True)
    return pngs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-root", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "hp3_clean_gt_v1")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "jdd_gt_v1")
    parser.add_argument("--div2k-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "div2k")
    parser.add_argument("--with-train", action="store_true", help="Also download DIV2K_train_HR.zip (~3.5 GB)")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--valid-timeout-s", type=int, default=240)
    parser.add_argument("--train-timeout-s", type=int, default=300)
    args = parser.parse_args()

    hp3_info = extract_hp3_superpixel(args.gt_root, args.out_root)
    div2k_meta: dict[str, object] = {}

    if not args.skip_download:
        valid_zip = args.div2k_dir / "DIV2K_valid_HR.zip"
        if download_with_progress(DIV2K_VALID_URL, valid_zip, timeout_s=args.valid_timeout_s):
            pngs = unzip_if_needed(valid_zip, args.div2k_dir, "DIV2K_valid_HR")
            div2k_meta["DIV2K_valid_HR"] = {
                "zip": valid_zip.name,
                "size_bytes": valid_zip.stat().st_size,
                "sha256": sha256_file(valid_zip),
                "count": len(pngs),
            }
        if args.with_train:
            train_zip = args.div2k_dir / "DIV2K_train_HR.zip"
            if download_with_progress(DIV2K_TRAIN_URL, train_zip, timeout_s=args.train_timeout_s):
                pngs = unzip_if_needed(train_zip, args.div2k_dir, "DIV2K_train_HR")
                div2k_meta["DIV2K_train_HR"] = {
                    "zip": train_zip.name,
                    "size_bytes": train_zip.stat().st_size,
                    "sha256": sha256_file(train_zip),
                    "count": len(pngs),
                }

    meta = {
        "hp3_superpixel": hp3_info,
        "div2k": div2k_meta,
    }
    meta_path = args.out_root / "metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SAVED] {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
