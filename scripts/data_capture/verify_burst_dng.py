#!/usr/bin/env python3
"""Scientific DNG burst verifier (pure stdlib + numpy, zero external DNG libs required).

Checks per-frame DNG IFD/SubIFD tags (`CFAPattern`, `BlackLevel`, `WhiteLevel`,
`ActiveArea`, `NoiseProfile`, `AsShotNeutral`, `ColorMatrix1`, `OpcodeList*`)
and pixel-level burst consistency (exposure drift, non-duplicate sequential frames,
noise floor).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

TYPE_SIZES = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    6: 1,   # SBYTE
    7: 1,   # UNDEFINED
    8: 2,   # SSHORT
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
}

CFA_COLOR = {0: "R", 1: "G", 2: "B"}

TAGS = {
    254: "NewSubfileType",
    256: "ImageWidth",
    257: "ImageLength",
    258: "BitsPerSample",
    259: "Compression",
    262: "PhotometricInterpretation",
    273: "StripOffsets",
    277: "SamplesPerPixel",
    278: "RowsPerStrip",
    279: "StripByteCounts",
    322: "TileWidth",
    323: "TileLength",
    324: "TileOffsets",
    325: "TileByteCounts",
    330: "SubIFDs",
    33421: "CFARepeatPatternDim",
    33422: "CFAPattern",
    33434: "ExposureTime",
    34855: "ISOSpeedRatings",
    50706: "DNGVersion",
    50714: "BlackLevel",
    50717: "WhiteLevel",
    50720: "DefaultCropSize",
    50721: "ColorMatrix1",
    50728: "AsShotNeutral",
    50829: "ActiveArea",
    51008: "OpcodeList1",
    51009: "OpcodeList2",
    51010: "OpcodeList3",
    51041: "NoiseProfile",
}


def _read_values(buf: bytes, endian: str, ftype: int, count: int, val_bytes: bytes) -> Any:
    sz = TYPE_SIZES.get(ftype)
    if sz is None:
        return None
    total = sz * count
    if total <= 4:
        raw = val_bytes[:total]
    else:
        (offset,) = struct.unpack(endian + "I", val_bytes)
        raw = buf[offset : offset + total]
    if ftype == 1:
        return list(raw)
    if ftype == 2:
        return raw.rstrip(b"\x00").decode("ascii", errors="replace")
    if ftype == 3:
        return list(struct.unpack(f"{endian}{count}H", raw))
    if ftype == 4:
        return list(struct.unpack(f"{endian}{count}I", raw))
    if ftype == 5:
        vals = struct.unpack(f"{endian}{count * 2}I", raw)
        return [vals[2 * i] / vals[2 * i + 1] if vals[2 * i + 1] else 0.0 for i in range(count)]
    if ftype == 6:
        return list(struct.unpack(f"{endian}{count}b", raw))
    if ftype == 7:
        return f"<{len(raw)} bytes>"
    if ftype == 8:
        return list(struct.unpack(f"{endian}{count}h", raw))
    if ftype == 9:
        return list(struct.unpack(f"{endian}{count}i", raw))
    if ftype == 10:
        vals = struct.unpack(f"{endian}{count * 2}i", raw)
        return [vals[2 * i] / vals[2 * i + 1] if vals[2 * i + 1] else 0.0 for i in range(count)]
    if ftype == 11:
        return list(struct.unpack(f"{endian}{count}f", raw))
    if ftype == 12:
        return list(struct.unpack(f"{endian}{count}d", raw))
    return None


def _parse_ifd(buf: bytes, endian: str, offset: int) -> dict[str, Any]:
    (n_entries,) = struct.unpack_from(endian + "H", buf, offset)
    out: dict[str, Any] = {}
    pos = offset + 2
    for _ in range(n_entries):
        tag, ftype, count = struct.unpack_from(endian + "HHI", buf, pos)
        val_bytes = buf[pos + 8 : pos + 12]
        name = TAGS.get(tag)
        if name:
            out[name] = _read_values(buf, endian, ftype, count, val_bytes)
        pos += 12
    return out


def parse_dng(path: Path) -> tuple[dict[str, Any], np.ndarray | None]:
    buf = path.read_bytes()
    bo = buf[:2]
    if bo == b"II":
        endian = "<"
    elif bo == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Not a TIFF/DNG file: {path}")
    magic, ifd0_off = struct.unpack_from(endian + "HI", buf, 2)
    if magic != 42:
        raise ValueError(f"Invalid TIFF magic {magic}: {path}")

    ifd0 = _parse_ifd(buf, endian, ifd0_off)
    ifds = [ifd0]
    for sub_off in ifd0.get("SubIFDs", []) or []:
        ifds.append(_parse_ifd(buf, endian, int(sub_off)))

    # Pick the full-resolution CFA raw IFD
    raw_ifd = ifd0
    for d in ifds:
        if d.get("PhotometricInterpretation") == [32803] or "CFAPattern" in d:
            raw_ifd = d
            if (d.get("ImageWidth") or [0])[0] > 1000:
                break

    merged = dict(ifd0)
    merged.update(raw_ifd)

    # Extract uncompressed 16-bit Bayer pixels
    img = None
    comp = (raw_ifd.get("Compression") or [0])[0]
    bps = (raw_ifd.get("BitsPerSample") or [0])[0]
    w = (raw_ifd.get("ImageWidth") or [0])[0]
    h = (raw_ifd.get("ImageLength") or [0])[0]
    if comp == 1 and bps == 16 and w > 0 and h > 0:
        dt = np.dtype(endian + "u2")
        if "StripOffsets" in raw_ifd and "StripByteCounts" in raw_ifd:
            chunks = []
            for off, cnt in zip(raw_ifd["StripOffsets"], raw_ifd["StripByteCounts"]):
                chunks.append(buf[off : off + cnt])
            raw_bytes = b"".join(chunks)
            if len(raw_bytes) == w * h * 2:
                img = np.frombuffer(raw_bytes, dtype=dt).reshape(h, w)
        elif "TileOffsets" in raw_ifd and "TileByteCounts" in raw_ifd:
            tw = raw_ifd["TileWidth"][0]
            th = raw_ifd["TileLength"][0]
            img = np.zeros((h, w), dtype=dt)
            nx = (w + tw - 1) // tw
            for ti, (off, cnt) in enumerate(zip(raw_ifd["TileOffsets"], raw_ifd["TileByteCounts"])):
                tx = (ti % nx) * tw
                ty = (ti // nx) * th
                tile = np.frombuffer(buf[off : off + cnt], dtype=dt).reshape(th, tw)
                cw = min(tw, w - tx)
                ch = min(th, h - ty)
                img[ty : ty + ch, tx : tx + cw] = tile[:ch, :cw]
    return merged, img


def cfa_str(tags: dict[str, Any]) -> str:
    pat = tags.get("CFAPattern")
    if not pat:
        return "N/A"
    return "".join(CFA_COLOR.get(int(v), "?") for v in pat)


def verify_burst(burst_dir: Path) -> int:
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    if not dngs:
        print(f"[FAIL] No frame_*.dng found in {burst_dir}")
        return 1

    print(f"\n===== VERIFYING BURST: {burst_dir.name} ({len(dngs)} DNGs) =====")
    meta_path = burst_dir / "burst_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames = meta.get("frames", [])
        ts_list = [f.get("timestampNs") for f in frames if f.get("timestampNs") is not None]
        isos = sorted(set(f.get("iso") for f in frames if f.get("iso") is not None))
        exps = sorted(set(f.get("exposureTimeNs") for f in frames if f.get("exposureTimeNs") is not None))
        print(
            f"META: cam={meta.get('cameraId')} zoom={meta.get('zoomRatio')}x "
            f"scene={meta.get('scene')} saved={meta.get('savedFrames')}/{meta.get('requestedFrames')} "
            f"elapsed={meta.get('elapsedMs')}ms staticCFA={meta.get('staticCfaName')}"
        )
        print(f"META LOCK: ISOs={isos} ExpNs={exps}")
        if len(ts_list) >= 2:
            ts_sorted = sorted(ts_list)
            dt_ms = [(ts_sorted[i + 1] - ts_sorted[i]) / 1e6 for i in range(len(ts_sorted) - 1)]
            print(f"FRAME INTERVALS (ms): {[round(x, 1) for x in dt_ms]}")
    else:
        print("META: burst_meta.json not found")

    ref_img = None
    means = []
    dup_count = 0
    print("\n| File | Size (MB) | Dims | CFA | Black | White | Mean | Std | p01 / p50 / p99 | Clip% | MAD vs f0 |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for idx, dng in enumerate(dngs):
        tags, img = parse_dng(dng)
        w = (tags.get("ImageWidth") or [0])[0]
        h = (tags.get("ImageLength") or [0])[0]
        cfa = cfa_str(tags)
        bl = tags.get("BlackLevel")
        wl = (tags.get("WhiteLevel") or [None])[0]
        if idx == 0:
            print_tags = {
                "BitsPerSample": tags.get("BitsPerSample"),
                "Compression": tags.get("Compression"),
                "ActiveArea": tags.get("ActiveArea"),
                "DefaultCropSize": tags.get("DefaultCropSize"),
                "AsShotNeutral": [round(x, 4) for x in tags["AsShotNeutral"]] if tags.get("AsShotNeutral") else None,
                "ColorMatrix1": [round(x, 4) for x in tags["ColorMatrix1"]] if tags.get("ColorMatrix1") else None,
                "NoiseProfile": [f"{x:.3e}" for x in tags["NoiseProfile"]] if tags.get("NoiseProfile") else None,
                "OpcodeList1": tags.get("OpcodeList1"),
                "OpcodeList2": tags.get("OpcodeList2"),
                "OpcodeList3": tags.get("OpcodeList3"),
            }
            print(f"DNG TAGS (frame_00): {json.dumps(print_tags, ensure_ascii=False)}")
        if img is None:
            print(f"| {dng.name} | {dng.stat().st_size/1e6:.2f} | {w}x{h} | {cfa} | {bl} | {wl} | (compressed/unparsed) | - | - | - | - |")
            continue

        f = img.astype(np.float32)
        m = float(f.mean())
        sd = float(f.std())
        p01, p50, p99 = [float(x) for x in np.percentile(f[::4, ::4], [1, 50, 99])]
        clip_pct = float((img >= wl).mean() * 100.0) if wl else 0.0
        means.append(m)
        if ref_img is None:
            ref_img = img
            mad_str = "ref"
        else:
            mad = float(np.mean(np.abs(f - ref_img.astype(np.float32))))
            if mad == 0.0:
                dup_count += 1
            mad_str = f"{mad:.2f}"
        print(
            f"| {dng.name} | {dng.stat().st_size/1e6:.2f} | {w}x{h} | {cfa} | "
            f"{bl} | {wl} | {m:.1f} | {sd:.1f} | {p01:.0f}/{p50:.0f}/{p99:.0f} | "
            f"{clip_pct:.3f}% | {mad_str} |"
        )

    if means:
        drift_pct = (max(means) - min(means)) / max(means[0], 1e-6) * 100.0
        status = "PASS" if dup_count == 0 and drift_pct < 5.0 else "WARN"
        print(f"\n[{status}] Exposure drift: {drift_pct:.2f}% | Duplicate frames: {dup_count}")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_burst_dng.py <burst_dir> [<burst_dir2> ...]", file=sys.stderr)
        return 2
    rc = 0
    for arg in sys.argv[1:]:
        rc |= verify_burst(Path(arg))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
