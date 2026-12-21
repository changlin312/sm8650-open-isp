"""DNG / Bayer RAW I/O for Meizu 21 (HP3 GBRG 16-bit uncompressed DNG) & AGC reference."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rawpy

TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
CFA_COLOR = {0: "R", 1: "G", 2: "B"}


@dataclass
class RawFrameMeta:
    path: Path
    width: int
    height: int
    cfa: str
    black_level: list[float]       # 4 values in CFA order
    white_level: float
    noise_profile: list[float]     # [a0, b0, a1, b1, a2, b2]
    as_shot_neutral: list[float]   # [r, g, b]
    color_matrix1: np.ndarray      # (3, 3) XYZ -> cam
    iso: int
    exposure_ns: int


def _read_tag_raw(buf: bytes, endian: str, ftype: int, count: int, val_bytes: bytes) -> Any:
    sz = TYPE_SIZES.get(ftype)
    if sz is None:
        return None
    total = sz * count
    if total <= 4:
        raw = val_bytes[:total]
    else:
        (off,) = struct.unpack(endian + "I", val_bytes)
        raw = buf[off : off + total]
    if ftype == 1:
        return list(raw)
    if ftype == 3:
        return list(struct.unpack(f"{endian}{count}H", raw))
    if ftype == 4:
        return list(struct.unpack(f"{endian}{count}I", raw))
    if ftype == 5:
        v = struct.unpack(f"{endian}{count * 2}I", raw)
        return [v[2 * i] / v[2 * i + 1] if v[2 * i + 1] else 0.0 for i in range(count)]
    if ftype == 10:
        v = struct.unpack(f"{endian}{count * 2}i", raw)
        return [v[2 * i] / v[2 * i + 1] if v[2 * i + 1] else 0.0 for i in range(count)]
    if ftype == 11:
        return list(struct.unpack(f"{endian}{count}f", raw))
    if ftype == 12:
        return list(struct.unpack(f"{endian}{count}d", raw))
    return None


def _find_ifd_entries(buf: bytes, endian: str, ifd_off: int) -> list[tuple[int, int, int, int]]:
    """Return list of (tag, ftype, count, entry_pos)."""
    (n,) = struct.unpack_from(endian + "H", buf, ifd_off)
    out = []
    pos = ifd_off + 2
    for _ in range(n):
        tag, ftype, count = struct.unpack_from(endian + "HHI", buf, pos)
        out.append((tag, ftype, count, pos))
        pos += 12
    return out


def _get_ifd_dict(buf: bytes, endian: str, ifd_off: int) -> dict[int, Any]:
    d: dict[int, Any] = {}
    for tag, ftype, count, pos in _find_ifd_entries(buf, endian, ifd_off):
        d[tag] = _read_tag_raw(buf, endian, ftype, count, buf[pos + 8 : pos + 12])
    return d


def load_dng_frame(path: Path, meta_entry: dict[str, Any] | None = None) -> tuple[np.ndarray, RawFrameMeta]:
    """Load uncompressed 16-bit Bayer DNG and normalize to float32 [0, 1] linear domain."""
    buf = path.read_bytes()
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
    if 273 in raw_ifd and 279 in raw_ifd:
        chunks = [buf[o : o + c] for o, c in zip(raw_ifd[273], raw_ifd[279])]
        raw_u16 = np.frombuffer(b"".join(chunks), dtype=dt).reshape(h, w).copy()
    else:
        tw, th = int(raw_ifd[322][0]), int(raw_ifd[323][0])
        raw_u16 = np.zeros((h, w), dtype=dt)
        nx = (w + tw - 1) // tw
        for ti, (o, c) in enumerate(zip(raw_ifd[324], raw_ifd[325])):
            tx, ty = (ti % nx) * tw, (ti // nx) * th
            tile = np.frombuffer(buf[o : o + c], dtype=dt).reshape(th, tw)
            raw_u16[ty : min(h, ty + th), tx : min(w, tx + tw)] = tile[: min(th, h - ty), : min(tw, w - tx)]

    cfa_pat = raw_ifd.get(33422, ifd0.get(33422, [1, 2, 0, 1]))
    cfa = "".join(CFA_COLOR.get(int(v), "?") for v in cfa_pat)
    bl = [float(x) for x in raw_ifd.get(50714, ifd0.get(50714, [64.0] * 4))]
    if len(bl) == 1:
        bl = bl * 4
    wl = float(raw_ifd.get(50717, ifd0.get(50717, [1023.0]))[0])
    np_vals = [float(x) for x in ifd0.get(51041, [1e-4, 1e-6] * 3)]
    asn = [float(x) for x in ifd0.get(50728, [0.5, 1.0, 0.5])]
    cm1 = np.array(ifd0.get(50721, [1, 0, 0, 0, 1, 0, 0, 0, 1]), dtype=np.float32).reshape(3, 3)

    iso = int(meta_entry.get("iso", 100)) if meta_entry else int(ifd0.get(34855, [100])[0])
    exp_ns = int(meta_entry.get("exposureTimeNs", 0)) if meta_entry else int(round((ifd0.get(33434, [0.0])[0]) * 1e9))

    # Subtract per-CFA black level and normalize to [0, 1]
    f = raw_u16.astype(np.float32)
    bl_map = np.zeros_like(f)
    bl_map[0::2, 0::2] = bl[0]
    bl_map[0::2, 1::2] = bl[1]
    bl_map[1::2, 0::2] = bl[2]
    bl_map[1::2, 1::2] = bl[3]
    denom = max(1.0, wl - float(np.mean(bl)))
    norm = np.clip((f - bl_map) / denom, 0.0, 1.0)

    meta = RawFrameMeta(
        path=path,
        width=w,
        height=h,
        cfa=cfa,
        black_level=bl,
        white_level=wl,
        noise_profile=np_vals,
        as_shot_neutral=asn,
        color_matrix1=cm1,
        iso=iso,
        exposure_ns=exp_ns,
    )
    return norm, meta


def load_burst(burst_dir: Path) -> tuple[list[np.ndarray], list[RawFrameMeta], dict[str, Any]]:
    meta_json = json.loads((burst_dir / "burst_meta.json").read_text(encoding="utf-8"))
    frames_meta_map = {f["file"]: f for f in meta_json.get("frames", [])}
    dngs = sorted(burst_dir.glob("frame_*.dng"))
    imgs, metas = [], []
    for p in dngs:
        img, m = load_dng_frame(p, frames_meta_map.get(p.name))
        imgs.append(img)
        metas.append(m)
    return imgs, metas, meta_json


def pack_bayer_4ch(bayer: np.ndarray, cfa: str = "GBRG") -> np.ndarray:
    """Pack (H, W) Bayer into canonical (H/2, W/2, 4) order [R, Gr, Gb, B]."""
    p00 = bayer[0::2, 0::2]
    p01 = bayer[0::2, 1::2]
    p10 = bayer[1::2, 0::2]
    p11 = bayer[1::2, 1::2]
    if cfa == "GBRG":
        return np.stack([p10, p00, p11, p01], axis=-1)
    if cfa == "RGGB":
        return np.stack([p00, p01, p10, p11], axis=-1)
    if cfa == "GRBG":
        return np.stack([p01, p00, p11, p10], axis=-1)
    if cfa == "BGGR":
        return np.stack([p11, p10, p01, p00], axis=-1)
    raise ValueError(f"Unsupported CFA: {cfa}")


def unpack_bayer_4ch(planes: np.ndarray, cfa: str = "GBRG") -> np.ndarray:
    """Inverse of pack_bayer_4ch: (H/2, W/2, 4) [R, Gr, Gb, B] -> (H, W) Bayer."""
    r, gr, gb, b = planes[..., 0], planes[..., 1], planes[..., 2], planes[..., 3]
    h2, w2 = r.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=planes.dtype)
    if cfa == "GBRG":
        out[0::2, 0::2] = gr
        out[0::2, 1::2] = b
        out[1::2, 0::2] = r
        out[1::2, 1::2] = gb
    elif cfa == "RGGB":
        out[0::2, 0::2] = r
        out[0::2, 1::2] = gr
        out[1::2, 0::2] = gb
        out[1::2, 1::2] = b
    elif cfa == "GRBG":
        out[0::2, 0::2] = gr
        out[0::2, 1::2] = r
        out[1::2, 0::2] = b
        out[1::2, 1::2] = gb
    elif cfa == "BGGR":
        out[0::2, 0::2] = b
        out[0::2, 1::2] = gb
        out[1::2, 0::2] = gr
        out[1::2, 1::2] = r
    else:
        raise ValueError(f"Unsupported CFA: {cfa}")
    return out


def write_bayer_dng_like(ref_dng_path: Path, bayer_float01: np.ndarray, out_dng_path: Path) -> None:
    """Clone uncompressed 16-bit DNG metadata from ref_dng_path and write full 16-bit [0, 65535] linear Bayer."""
    buf = bytearray(ref_dng_path.read_bytes())
    endian = "<" if buf[:2] == b"II" else ">"
    _, ifd0_off = struct.unpack_from(endian + "HI", buf, 2)
    ifd0 = _get_ifd_dict(bytes(buf), endian, ifd0_off)

    raw_ifd_off = ifd0_off
    raw_ifd = ifd0
    for sub_off in ifd0.get(330, []) or []:
        cand = _get_ifd_dict(bytes(buf), endian, int(sub_off))
        if cand.get(262) == [32803] or 33422 in cand:
            raw_ifd = cand
            raw_ifd_off = int(sub_off)
            if (cand.get(256) or [0])[0] > 1000:
                break

    w = int(raw_ifd[256][0])
    h = int(raw_ifd[257][0])
    if bayer_float01.shape != (h, w):
        raise ValueError(f"Shape mismatch: expected {(h, w)}, got {bayer_float01.shape}")

    u16 = np.round(np.clip(bayer_float01, 0.0, 1.0) * 65535.0).astype(np.dtype(endian + "u2"))
    raw_bytes = u16.tobytes()

    # Overwrite strip bytes in place
    offs = raw_ifd[273]
    cnts = raw_ifd[279]
    cursor = 0
    for o, c in zip(offs, cnts):
        buf[o : o + c] = raw_bytes[cursor : cursor + c]
        cursor += c
    if cursor != len(raw_bytes):
        raise RuntimeError(f"Strip byte total mismatch: wrote {cursor}, expected {len(raw_bytes)}")

    # Patch BlackLevel -> 0 and WhiteLevel -> 65535 in both IFD0 and raw SubIFD (if present)
    def patch_levels(target_ifd_off: int) -> None:
        for tag, ftype, count, pos in _find_ifd_entries(bytes(buf), endian, target_ifd_off):
            if tag == 50714:  # BlackLevel
                if ftype == 5:  # RATIONAL (num/den)
                    if count * 8 <= 4:
                        struct.pack_into(endian + "II", buf, pos + 8, 0, 1)
                    else:
                        (off,) = struct.unpack_from(endian + "I", buf, pos + 8)
                        for i in range(count):
                            struct.pack_into(endian + "II", buf, off + i * 8, 0, 1)
                elif ftype == 4:  # LONG
                    if count == 1:
                        struct.pack_into(endian + "I", buf, pos + 8, 0)
                    else:
                        (off,) = struct.unpack_from(endian + "I", buf, pos + 8)
                        for i in range(count):
                            struct.pack_into(endian + "I", buf, off + i * 4, 0)
                elif ftype == 3:  # SHORT
                    if count * 2 <= 4:
                        for i in range(count):
                            struct.pack_into(endian + "H", buf, pos + 8 + i * 2, 0)
                    else:
                        (off,) = struct.unpack_from(endian + "I", buf, pos + 8)
                        for i in range(count):
                            struct.pack_into(endian + "H", buf, off + i * 2, 0)
            elif tag == 50717:  # WhiteLevel
                if ftype == 4:
                    if count == 1:
                        struct.pack_into(endian + "I", buf, pos + 8, 65535)
                    else:
                        (off,) = struct.unpack_from(endian + "I", buf, pos + 8)
                        for i in range(count):
                            struct.pack_into(endian + "I", buf, off + i * 4, 65535)
                elif ftype == 3:
                    if count * 2 <= 4:
                        for i in range(count):
                            struct.pack_into(endian + "H", buf, pos + 8 + i * 2, 65535)
                    else:
                        (off,) = struct.unpack_from(endian + "I", buf, pos + 8)
                        for i in range(count):
                            struct.pack_into(endian + "H", buf, off + i * 2, 65535)

    patch_levels(ifd0_off)
    if raw_ifd_off != ifd0_off:
        patch_levels(raw_ifd_off)

    out_dng_path.parent.mkdir(parents=True, exist_ok=True)
    out_dng_path.write_bytes(buf)


def load_rawpy_linear_wb(dng_path: Path) -> np.ndarray:
    """Convenience check reader via rawpy."""
    with rawpy.imread(str(dng_path)) as raw:
        return raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8,
            gamma=(2.222, 4.5),
            user_sat=None,
        )
