#!/usr/bin/env python3
"""Vectorized PyTorch/NumPy RCD (Ratio Corrected Demosaicking) reference helper
for RGGB Bayer [0, 1] linear space (zero disk I/O, exact parity across synthetic
validation crops and 4-scene real blind-test evaluations).

Implements the core RCD algorithm:
  1. 3x3 binomial low-pass filter (lpf) at R/B sites.
  2. Vertical / Horizontal high-frequency gradient discrimination (VH_disc).
  3. Directional ratio-corrected Green interpolation at R/B sites.
  4. Color-difference (R-G, B-G) interpolation at opposite R/B sites (via PQ
     diagonal discrimination) and at Green sites (via VH_disc).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Shift (B, 1, H, W) tensor by sampling (y+dy, x+dx) with Bayer-parity-safe reflect."""
    # For reflect padding by p, reflect index matches (0,1,2... -> 2,1,0,1,2...) which preserves parity!
    p = max(abs(dy), abs(dx))
    if p == 0:
        return x
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    h, w = x.shape[-2], x.shape[-1]
    return xp[..., p + dy : p + dy + h, p + dx : p + dx + w]


@torch.no_grad()
def rcd_demosaic_rggb_torch(
    bayer: torch.Tensor,
    wb_gains: tuple[float, float, float] | torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Demosaic canonical RGGB (B, 1, H, W) linear tensor -> (B, 3, H, W) linear RGB.

    When wb_gains=(wb_r, wb_g, wb_b) is provided, applies WB pre-scaling before
    ratio-corrected Green interpolation and divides back afterwards (matching
    engine/develop/rcd_demosaic.cpp Pass 0), preventing magenta/green bias on
    neutral surfaces. Expects even H, W >= 8.
    """
    assert bayer.ndim == 4 and bayer.shape[1] == 1
    b, _, h, w = bayer.shape
    device = bayer.device
    dtype = torch.float32
    x = bayer.to(dtype).clamp_min(0.0)

    # Bayer phase masks (RGGB)
    yy = torch.arange(h, device=device).view(1, 1, h, 1) % 2
    xx = torch.arange(w, device=device).view(1, 1, 1, w) % 2
    m_r = (yy == 0) & (xx == 0)
    m_gr = (yy == 0) & (xx == 1)
    m_gb = (yy == 1) & (xx == 0)
    m_b = (yy == 1) & (xx == 1)
    m_g = m_gr | m_gb

    inv_wb: torch.Tensor | None = None
    if wb_gains is not None:
        if isinstance(wb_gains, torch.Tensor):
            wbt = wb_gains.to(device=device, dtype=dtype).view(b, 3, 1, 1).clamp_min(1e-4)
        else:
            wbt = torch.tensor(wb_gains, device=device, dtype=dtype).view(1, 3, 1, 1).clamp_min(1e-4)
        wb_map = torch.where(m_r, wbt[:, 0:1], torch.where(m_b, wbt[:, 2:3], wbt[:, 1:2]))
        x = x * wb_map
        inv_wb = 1.0 / wbt

    # Pad once with parity-preserving reflect padding of 6
    p = 6
    xp = F.pad(x, (p, p, p, p), mode="reflect")

    def s(dy: int, dx: int) -> torch.Tensor:
        return xp[..., p + dy : p + dy + h, p + dx : p + dx + w]

    # 1. Low-pass filter (3x3 binomial)
    c = s(0, 0)
    n1, s1, w1, e1 = s(-1, 0), s(1, 0), s(0, -1), s(0, 1)
    nw1, ne1, sw1, se1 = s(-1, -1), s(-1, 1), s(1, -1), s(1, 1)
    lpf = 0.25 * (c + 0.5 * (n1 + s1 + w1 + e1) + 0.25 * (nw1 + ne1 + sw1 + se1))
    lpf = torch.where(m_g, c, lpf)
    lp = F.pad(lpf, (p, p, p, p), mode="reflect")

    def slp(dy: int, dx: int) -> torch.Tensor:
        return lp[..., p + dy : p + dy + h, p + dx : p + dx + w]

    # 2. V/H direction discrimination
    n2, s2, w2, e2 = s(-2, 0), s(2, 0), s(0, -2), s(0, 2)
    n3, s3, w3, e3 = s(-3, 0), s(3, 0), s(0, -3), s(0, 3)
    n4, s4, w4, e4 = s(-4, 0), s(4, 0), s(0, -4), s(0, 4)

    v_grad = (
        (n1 - s1).abs()
        + (n2 - c).abs()
        + (s2 - c).abs()
        + (n3 - n1).abs()
        + (s3 - s1).abs()
    )
    h_grad = (
        (w1 - e1).abs()
        + (w2 - c).abs()
        + (e2 - c).abs()
        + (w3 - w1).abs()
        + (e3 - e1).abs()
    )
    v_stat = (n2 + s2 - 2.0 * c).abs() + (n1 - s1).abs() + 0.5 * (n4 + s4 - 2.0 * c).abs()
    h_stat = (w2 + e2 - 2.0 * c).abs() + (w1 - e1).abs() + 0.5 * (w4 + e4 - 2.0 * c).abs()
    vh_v = (v_grad + v_stat).clamp_min(eps)
    vh_h = (h_grad + h_stat).clamp_min(eps)
    vh_raw = vh_h / (vh_h + vh_v)  # -> 1 prefers vertical, -> 0 prefers horizontal

    # Light 3x3 smoothing of vh_raw for stability
    vh_p = F.pad(vh_raw, (1, 1, 1, 1), mode="reflect")
    vh = (
        0.25 * vh_p[..., 1 : 1 + h, 1 : 1 + w]
        + 0.125 * (
            vh_p[..., 0:h, 1 : 1 + w]
            + vh_p[..., 2 : 2 + h, 1 : 1 + w]
            + vh_p[..., 1 : 1 + h, 0:w]
            + vh_p[..., 1 : 1 + h, 2 : 2 + w]
        )
        + 0.0625 * (
            vh_p[..., 0:h, 0:w]
            + vh_p[..., 0:h, 2 : 2 + w]
            + vh_p[..., 2 : 2 + h, 0:w]
            + vh_p[..., 2 : 2 + h, 2 : 2 + w]
        )
    )

    # 3. Directional ratio-corrected Green at R/B sites
    lpf_c = lpf.clamp_min(eps)
    v_est = (
        (n1 * (lpf_c / slp(-1, 0).clamp_min(eps)) + s1 * (lpf_c / slp(1, 0).clamp_min(eps))) * 0.5
    )
    h_est = (
        (w1 * (lpf_c / slp(0, -1).clamp_min(eps)) + e1 * (lpf_c / slp(0, 1).clamp_min(eps))) * 0.5
    )
    # Clamp ratio-corrected estimate to prevent extreme blowups in near-zero shadows
    v_lin = 0.5 * (n1 + s1) + 0.25 * (2.0 * c - n2 - s2)
    h_lin = 0.5 * (w1 + e1) + 0.25 * (2.0 * c - w2 - e2)
    # Blend ratio-corrected with Hamilton-Adams based on shadow brightness
    ratio_w = (lpf_c / (lpf_c + 0.01)).clamp(0.0, 1.0)
    g_v = ratio_w * v_est + (1.0 - ratio_w) * v_lin
    g_h = ratio_w * h_est + (1.0 - ratio_w) * h_lin
    g_rb = (vh * g_v + (1.0 - vh) * g_h).clamp(0.0, 1.0)
    g = torch.where(m_g, c, g_rb)

    # 4. Color differences at known R/B sites
    gp = F.pad(g, (2, 2, 2, 2), mode="reflect")

    def sg(dy: int, dx: int) -> torch.Tensor:
        return gp[..., 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    diff_r = torch.where(m_r, c - g, torch.zeros_like(c))
    diff_b = torch.where(m_b, c - g, torch.zeros_like(c))
    drp = F.pad(diff_r, (2, 2, 2, 2), mode="reflect")
    dbp = F.pad(diff_b, (2, 2, 2, 2), mode="reflect")

    def sdr(dy: int, dx: int) -> torch.Tensor:
        return drp[..., 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    def sdb(dy: int, dx: int) -> torch.Tensor:
        return dbp[..., 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    # Diagonal discrimination (P: NW-SE, Q: NE-SW) for opposite R/B sites
    p_grad = (nw1 - se1).abs() + (s(-2, -2) - c).abs() + (s(2, 2) - c).abs()
    q_grad = (ne1 - sw1).abs() + (s(-2, 2) - c).abs() + (s(2, -2) - c).abs()
    pq_p = (q_grad + eps) / (p_grad + q_grad + 2.0 * eps)  # -> 1 prefers NW-SE

    # R-G at B sites (diagonals)
    dr_diag = pq_p * 0.5 * (sdr(-1, -1) + sdr(1, 1)) + (1.0 - pq_p) * 0.5 * (sdr(-1, 1) + sdr(1, -1))
    # B-G at R sites (diagonals)
    db_diag = pq_p * 0.5 * (sdb(-1, -1) + sdb(1, 1)) + (1.0 - pq_p) * 0.5 * (sdb(-1, 1) + sdb(1, -1))

    # R-G at Gr (horizontal neighbors) and Gb (vertical neighbors)
    dr_at_gr = 0.5 * (sdr(0, -1) + sdr(0, 1))
    dr_at_gb = 0.5 * (sdr(-1, 0) + sdr(1, 0))
    # B-G at Gb (horizontal neighbors) and Gr (vertical neighbors)
    db_at_gb = 0.5 * (sdb(0, -1) + sdb(0, 1))
    db_at_gr = 0.5 * (sdb(-1, 0) + sdb(1, 0))

    r_out = g + torch.where(
        m_r,
        diff_r,
        torch.where(m_b, dr_diag, torch.where(m_gr, dr_at_gr, dr_at_gb)),
    )
    b_out = g + torch.where(
        m_b,
        diff_b,
        torch.where(m_r, db_diag, torch.where(m_gb, db_at_gb, db_at_gr)),
    )

    rgb_out = torch.cat([r_out, g, b_out], dim=1)
    if inv_wb is not None:
        rgb_out = rgb_out * inv_wb
    return rgb_out.clamp(0.0, 1.0)


def rcd_demosaic_bayer_np(
    bayer: np.ndarray,
    cfa: str = "GBRG",
    wb_gains: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Demosaic (H, W) linear Bayer [0, 1] numpy array -> (H, W, 3) linear RGB [0, 1]."""
    if cfa == "GBRG":
        rggb = np.ascontiguousarray(bayer[::-1, :])
    elif cfa == "BGGR":
        rggb = np.ascontiguousarray(bayer[::-1, ::-1])
    elif cfa == "GRBG":
        rggb = np.ascontiguousarray(bayer[:, ::-1])
    elif cfa == "RGGB":
        rggb = np.ascontiguousarray(bayer)
    else:
        raise ValueError(f"Unsupported CFA: {cfa}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_in = torch.from_numpy(rggb[None, None].astype(np.float32)).to(device)
    t_out = rcd_demosaic_rggb_torch(t_in, wb_gains=wb_gains)
    out = t_out[0].cpu().numpy().transpose(1, 2, 0)

    if cfa == "GBRG":
        return np.ascontiguousarray(out[::-1, :, :])
    if cfa == "BGGR":
        return np.ascontiguousarray(out[::-1, ::-1, :])
    if cfa == "GRBG":
        return np.ascontiguousarray(out[:, ::-1, :])
    return out


def unpack_rggb_4ch_to_bayer_torch(rggb_4ch: torch.Tensor) -> torch.Tensor:
    """(B, 4, H/2, W/2) [R, Gr, Gb, B] -> (B, 1, H, W) RGGB Bayer."""
    b, _, h2, w2 = rggb_4ch.shape
    out = rggb_4ch.new_empty(b, 1, h2 * 2, w2 * 2)
    out[:, 0, 0::2, 0::2] = rggb_4ch[:, 0]
    out[:, 0, 0::2, 1::2] = rggb_4ch[:, 1]
    out[:, 0, 1::2, 0::2] = rggb_4ch[:, 2]
    out[:, 0, 1::2, 1::2] = rggb_4ch[:, 3]
    return out
