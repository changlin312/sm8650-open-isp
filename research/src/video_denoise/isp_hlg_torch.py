#!/usr/bin/env python3
"""GPU-accelerated differentiable forward ISP matching RawVideoGlPipeline / LiveVideoGlPipeline.

Matches on-device GLSL shaders 1:1:
  - Malvar-He-Cutler 5x5 Demosaic (canonical RGGB)
  - WB -> Linear BT.2020 (D65)
  - HNCS Soft-Shoulder Tone Mapping (xPivot=0.082, gammaS=1.12, k=0.25, 74% luma / 26% per-ch)
  - BT.2100 HLG OETF -> [0, 1]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

HLG_A = 0.17883277
HLG_B = 0.28466892
HLG_C = 0.55991073

# Typical HP3 Camera WB -> Linear BT.2020 D65 matrix (row-normalized to preserve neutral gray)
DEFAULT_CAM_TO_BT2020 = [
    [1.18, -0.14, -0.04],
    [-0.08, 1.15, -0.07],
    [-0.02, -0.22, 1.24],
]


def _make_malvar_kernels(device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """Build exact 5x5 Malvar-He-Cutler kernels."""
    # G at R or B
    k_g_rb = torch.tensor(
        [
            [0, 0, -1, 0, 0],
            [0, 0, 2, 0, 0],
            [-1, 2, 4, 2, -1],
            [0, 0, 2, 0, 0],
            [0, 0, -1, 0, 0],
        ],
        dtype=dtype,
        device=device,
    ) / 8.0

    # R at Gr (or B at Gb)
    k_rb_horiz = torch.tensor(
        [
            [0, 0, 0.5, 0, 0],
            [0, -1, 0, -1, 0],
            [-1, 4, 5, 4, -1],
            [0, -1, 0, -1, 0],
            [0, 0, 0.5, 0, 0],
        ],
        dtype=dtype,
        device=device,
    ) / 8.0

    # R at Gb (or B at Gr)
    k_rb_vert = k_rb_horiz.t().contiguous()

    # R at B (or B at R)
    k_rb_diag = torch.tensor(
        [
            [0, 0, -1.5, 0, 0],
            [0, 2, 0, 2, 0],
            [-1.5, 0, 6, 0, -1.5],
            [0, 2, 0, 2, 0],
            [0, 0, -1.5, 0, 0],
        ],
        dtype=dtype,
        device=device,
    ) / 8.0

    return {
        "g_rb": k_g_rb.view(1, 1, 5, 5),
        "rb_h": k_rb_horiz.view(1, 1, 5, 5),
        "rb_v": k_rb_vert.view(1, 1, 5, 5),
        "rb_d": k_rb_diag.view(1, 1, 5, 5),
    }


def unpack_rggb_4ch_to_bayer(rggb_4ch: torch.Tensor) -> torch.Tensor:
    """(B, 4, H/2, W/2) canonical [R, Gr, Gb, B] -> (B, 1, H, W) RGGB mosaic."""
    b, _, h2, w2 = rggb_4ch.shape
    out = rggb_4ch.new_empty((b, 1, h2 * 2, w2 * 2))
    out[:, 0, 0::2, 0::2] = rggb_4ch[:, 0]
    out[:, 0, 0::2, 1::2] = rggb_4ch[:, 1]
    out[:, 0, 1::2, 0::2] = rggb_4ch[:, 2]
    out[:, 0, 1::2, 1::2] = rggb_4ch[:, 3]
    return out


_KERNEL_CACHE: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def malvar_5x5_demosaic_rggb_torch(rggb_4ch: torch.Tensor) -> torch.Tensor:
    """Exact Malvar-He-Cutler 5x5 Demosaic: (B, 4, H/2, W/2) -> (B, 3, H, W) Linear Camera RGB."""
    key = (rggb_4ch.device, rggb_4ch.dtype)
    kernels = _KERNEL_CACHE.get(key)
    if kernels is None:
        kernels = _make_malvar_kernels(rggb_4ch.device, rggb_4ch.dtype)
        _KERNEL_CACHE[key] = kernels

    bayer = unpack_rggb_4ch_to_bayer(rggb_4ch)
    pad = F.pad(bayer, (2, 2, 2, 2), mode="reflect")
    g_rb = F.conv2d(pad, kernels["g_rb"])
    rb_h = F.conv2d(pad, kernels["rb_h"])
    rb_v = F.conv2d(pad, kernels["rb_v"])
    rb_d = F.conv2d(pad, kernels["rb_d"])

    b, _, h, w = bayer.shape
    r = bayer.new_empty((b, 1, h, w))
    g = bayer.new_empty((b, 1, h, w))
    bl = bayer.new_empty((b, 1, h, w))

    # (0, 0): R site
    r[:, :, 0::2, 0::2] = bayer[:, :, 0::2, 0::2]
    g[:, :, 0::2, 0::2] = g_rb[:, :, 0::2, 0::2]
    bl[:, :, 0::2, 0::2] = rb_d[:, :, 0::2, 0::2]

    # (0, 1): Gr site
    r[:, :, 0::2, 1::2] = rb_h[:, :, 0::2, 1::2]
    g[:, :, 0::2, 1::2] = bayer[:, :, 0::2, 1::2]
    bl[:, :, 0::2, 1::2] = rb_v[:, :, 0::2, 1::2]

    # (1, 0): Gb site
    r[:, :, 1::2, 0::2] = rb_v[:, :, 1::2, 0::2]
    g[:, :, 1::2, 0::2] = bayer[:, :, 1::2, 0::2]
    bl[:, :, 1::2, 0::2] = rb_h[:, :, 1::2, 0::2]

    # (1, 1): B site
    r[:, :, 1::2, 1::2] = rb_d[:, :, 1::2, 1::2]
    g[:, :, 1::2, 1::2] = g_rb[:, :, 1::2, 1::2]
    bl[:, :, 1::2, 1::2] = bayer[:, :, 1::2, 1::2]

    return torch.cat([r, g, bl], dim=1).clamp_min(0.0)


def hncs_raw_to_hlg_linear_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact match to RawVideoGlPipeline.java hncsRawToHlgLinear()."""
    x_pos = x.clamp_min(0.0)
    x_pivot = 0.082
    gamma_s = 1.12
    xs = x_pivot * torch.pow(x_pos.clamp_min(1e-6) / x_pivot, gamma_s)
    k = 0.25
    head = 1.0 - k
    t = (xs - k).clamp_min(0.0)
    shoulder = k + head * (t / (t + head))
    return torch.where(xs <= k, xs, shoulder)


def linear_to_hlg_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact forward BT.2100 HLG OETF -> [0, 1]."""
    x_pos = x.clamp_min(0.0)
    low = torch.sqrt(3.0 * x_pos.clamp_max(1.0 / 12.0))
    high = HLG_A * torch.log((12.0 * x_pos - HLG_B).clamp_min(1e-6)) + HLG_C
    return torch.where(x_pos <= (1.0 / 12.0), low, high).clamp(0.0, 1.0)


def cam_to_bt2020_hlg10_torch(
    cam_rgb: torch.Tensor,
    wb_gains: torch.Tensor,
    cam_to_bt2020: torch.Tensor | None = None,
    exposure_gain: torch.Tensor | float = 0.56,
) -> torch.Tensor:
    """Convert (B, 3, H, W) Linear Camera RGB -> (B, 3, H, W) BT.2020 HLG10 [0, 1].

    wb_gains: (B, 3) or (3,) [r_gain, 1.0, b_gain]
    exposure_gain: scalar or (B, 1, 1, 1)
    """
    b, _, h, w = cam_rgb.shape
    wb = wb_gains.to(cam_rgb.device, cam_rgb.dtype)
    if wb.ndim == 1:
        wb = wb.view(1, 3, 1, 1)
    else:
        wb = wb.view(b, 3, 1, 1)
    rgb_wb = cam_rgb.clamp_min(0.0) * wb

    if cam_to_bt2020 is None:
        m = torch.tensor(DEFAULT_CAM_TO_BT2020, device=cam_rgb.device, dtype=cam_rgb.dtype)
        bt2020 = torch.einsum("bchw,dc->bdhw", rgb_wb, m).clamp_min(0.0)
    elif cam_to_bt2020.ndim == 2:
        bt2020 = torch.einsum("bchw,dc->bdhw", rgb_wb, cam_to_bt2020.to(cam_rgb.device, cam_rgb.dtype)).clamp_min(0.0)
    else:
        bt2020 = torch.einsum("bchw,bdc->bdhw", rgb_wb, cam_to_bt2020.to(cam_rgb.device, cam_rgb.dtype)).clamp_min(0.0)

    if isinstance(exposure_gain, torch.Tensor):
        c0 = bt2020 * exposure_gain.view(-1, 1, 1, 1).to(cam_rgb.device, cam_rgb.dtype)
    else:
        c0 = bt2020 * float(exposure_gain)

    # BT.2020 luma-preserving (74%) + per-channel filmic (26%) soft-shoulder
    y_lin = (0.2627 * c0[:, 0:1] + 0.6780 * c0[:, 1:2] + 0.0593 * c0[:, 2:3]).clamp_min(1e-6)
    y_map = hncs_raw_to_hlg_linear_torch(y_lin)
    rgb_lum = c0 * (y_map / y_lin)
    rgb_ch = hncs_raw_to_hlg_linear_torch(c0)
    rgb = rgb_lum * 0.74 + rgb_ch * 0.26
    return linear_to_hlg_torch(rgb)


def bt2020_rgb_to_ycbcr_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert (B, 3, H, W) BT.2020 RGB [0, 1] -> (B, 3, H, W) [Y, Cb, Cr]."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.2627 * r + 0.6780 * g + 0.0593 * b
    cb = (b - y) / 1.8814
    cr = (r - y) / 1.4746
    return torch.cat([y, cb, cr], dim=1)


def pack_unshuffle2(rgb: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) -> (B, 12, H/2, W/2) PixelUnshuffle(2)."""
    return F.pixel_unshuffle(rgb, 2)


def unpack_shuffle2(packed: torch.Tensor) -> torch.Tensor:
    """(B, 12, H/2, W/2) -> (B, 3, H, W) PixelShuffle(2)."""
    return F.pixel_shuffle(packed, 2)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Constant patch exactness test
    c_r, c_g, c_b = 0.12, 0.25, 0.18
    rggb = torch.zeros(2, 4, 128, 128, device=dev)
    rggb[:, 0] = c_r
    rggb[:, 1] = c_g
    rggb[:, 2] = c_g
    rggb[:, 3] = c_b
    rgb = malvar_5x5_demosaic_rggb_torch(rggb)
    err = max(
        float((rgb[:, 0, 4:-4, 4:-4] - c_r).abs().max()),
        float((rgb[:, 1, 4:-4, 4:-4] - c_g).abs().max()),
        float((rgb[:, 2, 4:-4, 4:-4] - c_b).abs().max()),
    )
    hlg = cam_to_bt2020_hlg10_torch(rgb, torch.tensor([2.0, 1.0, 1.6], device=dev), exposure_gain=0.56)
    p = pack_unshuffle2(hlg)
    u = unpack_shuffle2(p)
    err_pu = float((hlg - u).abs().max())
    print(f"[OK] dev={dev} malvar_const_err={err:.2e} hlg_range=[{float(hlg.min()):.3f},{float(hlg.max()):.3f}] unshuffle_err={err_pu:.2e}")
    assert err < 1e-5 and err_pu == 0.0
