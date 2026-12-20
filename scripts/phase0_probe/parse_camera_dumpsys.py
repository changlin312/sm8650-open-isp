#!/usr/bin/env python3
"""Parse Android `dumpsys media.camera` output into a concise Camera2 RAW summary."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CFA_MAP = {
    "0": "RGGB",
    "1": "GRBG",
    "2": "GBRG",
    "3": "BGGR",
    "4": "RGB",
    "5": "MONO",
    "6": "NIR",
}

FACING_MAP = {
    "0": "FRONT",
    "1": "BACK",
    "2": "EXTERNAL",
}

CAPABILITY_NAMES = {
    "0": "BACKWARD_COMPATIBLE",
    "1": "MANUAL_SENSOR",
    "2": "MANUAL_POST_PROCESSING",
    "3": "RAW",
    "4": "PRIVATE_REPROCESSING",
    "5": "READ_SENSOR_SETTINGS",
    "6": "BURST_CAPTURE",
    "7": "YUV_REPROCESSING",
    "8": "DEPTH_OUTPUT",
    "9": "CONSTRAINED_HIGH_SPEED_VIDEO",
    "10": "MOTION_TRACKING",
    "11": "LOGICAL_MULTI_CAMERA",
    "12": "MONOCHROME",
    "13": "SECURE_IMAGE_DATA",
    "14": "SYSTEM_CAMERA",
    "15": "OFFLINE_PROCESSING",
    "16": "ULTRA_HIGH_RESOLUTION_SENSOR",
    "17": "REMOSAIC_REPROCESSING",
    "18": "DYNAMIC_RANGE_TEN_BIT",
    "19": "STREAM_USE_CASE",
    "20": "COLOR_SPACE_PROFILES",
}

DEVICE_HEADER_RE = re.compile(
    r"^== Camera HAL device device@[^/]+/[^/]+/(\d+) .* static information: =="
)
TAG_HEADER_RE = re.compile(r"^\s+([a-zA-Z0-9_.]+)\s+\([0-9a-fA-F]+\):\s+([a-z0-9]+)\[\d+\]")


def parse_devices(text: str) -> list[dict[str, object]]:
    lines = text.splitlines()
    devices: list[dict[str, object]] = []
    i = 0
    while i < len(lines):
        m = DEVICE_HEADER_RE.match(lines[i])
        if not m:
            i += 1
            continue
        cam_id = m.group(1)
        j = i + 1
        while j < len(lines) and not lines[j].startswith("== Camera HAL device "):
            j += 1
        block = lines[i:j]
        devices.append(parse_single_device(cam_id, block))
        i = j
    return devices


def parse_single_device(cam_id: str, block: list[str]) -> dict[str, object]:
    tags: dict[str, list[str]] = {}
    i = 0
    while i < len(block):
        m = TAG_HEADER_RE.match(block[i])
        if not m:
            i += 1
            continue
        tag_name = m.group(1)
        vals: list[str] = []
        k = i + 1
        while k < len(block) and block[k].startswith("        ["):
            vals.append(block[k].strip())
            k += 1
        tags[tag_name] = vals
        i = k

    def first_values(tag: str) -> str:
        raw = " ".join(tags.get(tag, []))
        return raw.replace("[", "").replace("]", "").strip()

    def parse_raw_configs(tag: str) -> list[str]:
        fmt_names = {
            "32": "RAW_SENSOR",
            "RAW_SENSOR": "RAW_SENSOR",
            "0x20": "RAW_SENSOR",
            "36": "RAW_PRIVATE",
            "37": "RAW10",
            "38": "RAW12",
        }
        out: list[str] = []
        for ln in tags.get(tag, []):
            tokens = ln.replace("[", "").replace("]", "").split()
            if len(tokens) == 4 and tokens[0] in fmt_names:
                out.append(f"{fmt_names[tokens[0]]} {tokens[1]}x{tokens[2]} ({tokens[3]})")
        return sorted(set(out))

    def parse_caps(tag: str) -> list[str]:
        raw = first_values(tag)
        if not raw:
            return []
        tokens = raw.split()
        names = []
        for t in tokens:
            if t in CAPABILITY_NAMES:
                names.append(CAPABILITY_NAMES[t])
            elif t.isupper() or "_" in t:
                names.append(t)
        return names

    def parse_cfa(tag: str) -> str:
        raw = first_values(tag)
        if not raw:
            return "N/A"
        tok = raw.split()[0]
        return CFA_MAP.get(tok, tok)

    def parse_facing(tag: str) -> str:
        raw = first_values(tag)
        if not raw:
            return "N/A"
        tok = raw.split()[0]
        return FACING_MAP.get(tok, tok)

    def parse_physical_ids(tag: str) -> str:
        vals = tags.get(tag, [])
        if not vals:
            return "-"
        joined = " ".join(vals)
        nums = re.findall(r"\b(\d+)\b", joined)
        if not nums:
            return joined
        # ASCII decimal bytes if printed as byte array (e.g. [50 0 51 0])
        if all(int(n) in range(0, 128) for n in nums) and "0" in nums:
            chars = []
            cur = []
            for n in nums:
                v = int(n)
                if v == 0:
                    if cur:
                        chars.append("".join(cur))
                        cur = []
                elif 32 <= v < 127:
                    cur.append(chr(v))
            if cur:
                chars.append("".join(cur))
            if chars:
                return ",".join(chars)
        return first_values(tag)

    raw_streams = parse_raw_configs("android.scaler.availableStreamConfigurations")
    raw_maxres = parse_raw_configs(
        "android.scaler.availableStreamConfigurationsMaximumResolution"
    )
    caps = parse_caps("android.request.availableCapabilities")
    key_caps = [
        c
        for c in caps
        if c
        in (
            "RAW",
            "LOGICAL_MULTI_CAMERA",
            "ULTRA_HIGH_RESOLUTION_SENSOR",
            "REMOSAIC_REPROCESSING",
            "MANUAL_SENSOR",
            "BURST_CAPTURE",
        )
    ]

    return {
        "id": cam_id,
        "facing": parse_facing("android.lens.facing"),
        "focal_lengths": first_values("android.lens.info.availableFocalLengths") or "N/A",
        "apertures": first_values("android.lens.info.availableApertures") or "N/A",
        "physical_size": first_values("android.sensor.info.physicalSize") or "N/A",
        "pixel_array": first_values("android.sensor.info.pixelArraySize") or "N/A",
        "active_array": first_values("android.sensor.info.activeArraySize") or "N/A",
        "active_array_maxres": first_values(
            "android.sensor.info.activeArraySizeMaximumResolution"
        )
        or "-",
        "cfa": parse_cfa("android.sensor.info.colorFilterArrangement"),
        "black_level": first_values("android.sensor.blackLevelPattern") or "N/A",
        "white_level": first_values("android.sensor.info.whiteLevel") or "N/A",
        "iso_range": first_values("android.sensor.info.sensitivityRange") or "N/A",
        "max_analog_iso": first_values("android.sensor.maxAnalogSensitivity") or "N/A",
        "raw_max_count": first_values("android.request.maxNumOutputStreams") or "N/A",
        "binning_factor": first_values("android.sensor.info.binningFactor") or "-",
        "zoom_ratio_range": first_values("android.control.zoomRatioRange") or "-",
        "physical_ids": parse_physical_ids("android.logicalMultiCamera.physicalIds"),
        "key_caps": key_caps,
        "raw_streams": raw_streams,
        "raw_maxres": raw_maxres,
        "sensor_orientation": first_values("android.sensor.orientation") or "N/A",
    }


def format_report(devices: list[dict[str, object]]) -> str:
    lines = [
        "| Cam ID | Facing | Focal (mm) | Physical Size (mm) | Active Array | CFA | Black Level | White Level | ISO Range (Analog Max) | Physical IDs | Key Caps |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for d in devices:
        iso_str = f"{d['iso_range']} ({d['max_analog_iso']})"
        caps_str = ", ".join(d["key_caps"]) if d["key_caps"] else "-"
        lines.append(
            f"| {d['id']} | {d['facing']} | {d['focal_lengths']} | {d['physical_size']} | "
            f"{d['active_array']} | {d['cfa']} | {d['black_level']} | {d['white_level']} | "
            f"{iso_str} | {d['physical_ids']} | {caps_str} |"
        )
    lines.append("")
    lines.append("### RAW Stream Configurations")
    for d in devices:
        lines.append(
            f"- **Cam {d['id']}** ({d['facing']}, orient={d['sensor_orientation']}, "
            f"zoom={d['zoom_ratio_range']}, maxStreams[RAW/YUV/STALL]={d['raw_max_count']}, binning={d['binning_factor']}):"
        )
        if d["raw_streams"]:
            lines.append(f"  - Standard: {', '.join(d['raw_streams'])}")
        else:
            lines.append("  - Standard: (none)")
        if d["raw_maxres"]:
            lines.append(f"  - MaxRes: {', '.join(d['raw_maxres'])} (activeArrayMaxRes={d['active_array_maxres']})")
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: parse_camera_dumpsys.py <dumpsys_media_camera.txt>", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8", errors="replace")
    devices = parse_devices(text)
    if not devices:
        print("No HAL camera devices found in dump.", file=sys.stderr)
        return 1
    print(format_report(devices))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
