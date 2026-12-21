"""Pure physical HDR+ pyramid block alignment & 2D DFT Wiener frequency-domain merge.

Accelerated with PyTorch (CUDA on RTX 3060, automatic CPU fallback).
Operates strictly in canonical 4-channel [R, Gr, Gb, B] linear domain to guarantee
even-coordinate Bayer alignment and zero false color shift.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _raised_cosine_window_2d(tile_size: int, device: torch.device) -> torch.Tensor:
    n = torch.arange(tile_size, device=device, dtype=torch.float32)
    w1d = 0.5 - 0.5 * torch.cos(2.0 * np.pi * (n + 0.5) / tile_size)
    return (w1d[:, None] * w1d[None, :]).clamp_min(1e-6)


def _build_luma_pyramid(luma: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """luma: (B, 1, H, W) float32 -> list from finest (0) to coarsest (levels-1)."""
    pyr = [luma]
    cur = luma
    for _ in range(1, levels):
        cur = F.avg_pool2d(cur, kernel_size=2, stride=2, ceil_mode=False)
        pyr.append(cur)
    return pyr


def _align_frame_to_ref(
    ref_pyr: list[torch.Tensor],
    alt_pyr: list[torch.Tensor],
    tile: int,
    stride: int,
    search_radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coarse-to-fine L1 tile alignment returning (dy, dx) grid in half-res coords.

    Shapes of returned dy, dx: (ny, nx) int64 tensors in level-0 (half-res 4ch) pixel units.
    """
    device = ref_pyr[0].device
    levels = len(ref_pyr)
    h0, w0 = ref_pyr[0].shape[-2:]
    ys0 = torch.arange(0, h0 - tile + 1, stride, device=device)
    xs0 = torch.arange(0, w0 - tile + 1, stride, device=device)
    ny, nx = len(ys0), len(xs0)

    # Maintain displacement grid at coarsest level, upsample & refine
    # Work with tile size scaled down at coarser levels (minimum 8)
    dy = torch.zeros((ny, nx), dtype=torch.long, device=device)
    dx = torch.zeros((ny, nx), dtype=torch.long, device=device)

    for lvl in range(levels - 1, -1, -1):
        scale = 1 << lvl
        ref = ref_pyr[lvl][0, 0]
        alt = alt_pyr[lvl][0, 0]
        hl, wl = ref.shape
        t_lvl = max(8, tile // scale)
        rad = search_radius if lvl > 0 else 2

        # Center coords of each tile mapped to this level
        yc = (ys0 + tile // 2) // scale
        xc = (xs0 + tile // 2) // scale
        y0_lvl = (yc - t_lvl // 2).clamp(0, max(0, hl - t_lvl))
        x0_lvl = (xc - t_lvl // 2).clamp(0, max(0, wl - t_lvl))

        if lvl < levels - 1:
            dy = dy * 2
            dx = dx * 2

        # Pad alt by rad so shifts never go out of bounds
        alt_pad = F.pad(alt[None, None], (rad, rad, rad, rad), mode="replicate")[0, 0]

        # Build tile coordinate grids: (ny, nx, t_lvl, t_lvl)
        ty = torch.arange(t_lvl, device=device)
        tx = torch.arange(t_lvl, device=device)
        base_y = y0_lvl[:, None] + ty[None, :]  # (ny, t_lvl)
        base_x = x0_lvl[:, None] + tx[None, :]  # (nx, t_lvl)

        # Evaluate candidate displacements in mini-batches over ny to keep VRAM tiny
        best_err = torch.full((ny, nx), float("inf"), device=device, dtype=torch.float32)
        best_dy = dy.clone()
        best_dx = dx.clone()

        for oy in range(-rad, rad + 1):
            for ox in range(-rad, rad + 1):
                cdy = dy + oy
                cdx = dx + ox
                # Shifted coordinates inside padded alt
                # Clamp safely to valid range [0, hl + 2*rad - t_lvl]
                sy0 = (y0_lvl[:, None] + cdy + rad).clamp(0, hl + 2 * rad - t_lvl)  # (ny, nx)
                sx0 = (x0_lvl[None, :] + cdx + rad).clamp(0, wl + 2 * rad - t_lvl)  # (ny, nx)
                # Compute L1 SAD in row chunks to stay fast & memory-light
                err = torch.empty((ny, nx), device=device, dtype=torch.float32)
                for r in range(0, ny, 8):
                    r_end = min(ny, r + 8)
                    ref_patch = ref[base_y[r:r_end, None, :, None], base_x[None, :, None, :]]  # (rb, nx, t, t)
                    ay = sy0[r:r_end, :, None, None] + ty[None, None, :, None]
                    ax = sx0[r:r_end, :, None, None] + tx[None, None, None, :]
                    alt_patch = alt_pad[ay, ax]
                    err[r:r_end] = (ref_patch - alt_patch).abs().mean(dim=(-2, -1))
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_dy = torch.where(better, cdy, best_dy)
                best_dx = torch.where(better, cdx, best_dx)
        dy, dx = best_dy, best_dx

    return dy, dx


@torch.no_grad()
def hdrplus_wiener_merge(
    frames_4ch: list[np.ndarray],
    noise_profile: list[float],
    white_minus_black: float = 959.0,
    tile_size: int = 32,
    tile_stride: int = 16,
    pyramid_levels: int = 4,
    search_radius: int = 4,
    wiener_c: float = 8.0,
    use_cuda: bool = True,
) -> tuple[np.ndarray, float]:
    """Align & frequency-domain Wiener-merge N 4-ch [R,Gr,Gb,B] linear frames.

    Returns:
        merged_4ch: (H/2, W/2, 4) float32 linear [0, 1]
        n_eff: empirical effective merged frame count (1.0 .. N)
    """
    n_frames = len(frames_4ch)
    if n_frames == 1:
        return frames_4ch[0].copy(), 1.0

    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    h, w, _ = frames_4ch[0].shape

    # Pad right/bottom to ensure exact tiling coverage
    rem_h = (tile_stride - (h - tile_size) % tile_stride) % tile_stride
    rem_w = (tile_stride - (w - tile_size) % tile_stride) % tile_stride
    hp, wp = h + rem_h, w + rem_w

    stack = np.stack(frames_4ch, axis=0).transpose(0, 3, 1, 2)  # (N, 4, H, W)
    t_stack = torch.from_numpy(stack).to(device=device, dtype=torch.float32)
    t_stack = F.pad(t_stack, (0, rem_w, 0, rem_h), mode="reflect")

    # Convert DNG NoiseProfile (normalized [0,1] variance = a*x + b)
    # Average R, G, B coefficients for luma variance estimate
    a_avg = float(np.mean(noise_profile[0::2]))
    b_avg = float(np.mean(noise_profile[1::2]))

    # Luma plane for alignment pyramid
    lumas = t_stack.mean(dim=1, keepdim=True)  # (N, 1, hp, wp)
    ref_pyr = _build_luma_pyramid(lumas[0:1], pyramid_levels)

    # Align each alternate frame to frame 0
    shifts_y = []
    shifts_x = []
    for k in range(1, n_frames):
        alt_pyr = _build_luma_pyramid(lumas[k : k + 1], pyramid_levels)
        dy_k, dx_k = _align_frame_to_ref(ref_pyr, alt_pyr, tile_size, tile_stride, search_radius)
        shifts_y.append(dy_k)
        shifts_x.append(dx_k)

    # 2D DFT Wiener merge with raised-cosine synthesis window
    win = _raised_cosine_window_2d(tile_size, device)  # (T, T)
    acc = torch.zeros((4, hp, wp), device=device, dtype=torch.float32)
    wsum = torch.zeros((1, hp, wp), device=device, dtype=torch.float32)

    ys = torch.arange(0, hp - tile_size + 1, tile_stride, device=device)
    xs = torch.arange(0, wp - tile_size + 1, tile_stride, device=device)
    ny, nx = len(ys), len(xs)

    ty = torch.arange(tile_size, device=device)
    tx = torch.arange(tile_size, device=device)
    eff_weight_sum = 0.0
    eff_tile_count = 0

    # Pre-pad alt frames for safe gathering
    max_shift = 64
    alts_pad = F.pad(t_stack[1:], (max_shift, max_shift, max_shift, max_shift), mode="replicate")
    ref_t = t_stack[0]

    for r in range(ny):
        y0 = int(ys[r].item())
        ref_row = torch.stack([ref_t[:, y0 : y0 + tile_size, int(xs[c]) : int(xs[c]) + tile_size] for c in range(nx)], dim=0)
        # (nx, 4, T, T)
        ref_fft = torch.fft.rfft2(ref_row * win[None, None])
        # Shot + read noise variance scaled by DFT energy (sum of win^2)
        tile_mean = ref_row.mean(dim=(-3, -2, -1)).clamp_min(0.0)  # (nx,)
        var_spatial = (a_avg * tile_mean + b_avg).clamp_min(1e-9)
        win_energy = float((win * win).sum().item())
        noise_pow = wiener_c * var_spatial * win_energy  # (nx,)

        merged_fft = ref_fft.clone()
        tile_neff = torch.ones((nx,), device=device, dtype=torch.float32)

        for k in range(n_frames - 1):
            dy_row = shifts_y[k][r].clamp(-max_shift, max_shift)  # (nx,)
            dx_row = shifts_x[k][r].clamp(-max_shift, max_shift)  # (nx,)
            ay = (y0 + max_shift + dy_row)[:, None, None] + ty[None, :, None]  # (nx, T, 1)
            ax = (xs + max_shift + dx_row)[:, None, None] + tx[None, None, :]  # (nx, 1, T)
            # Gather alt_k: (nx, 4, T, T)
            alt_k = alts_pad[k]  # (4, hp+2M, wp+2M)
            alt_tiles = alt_k[:, ay, ax].permute(1, 0, 2, 3)  # (nx, 4, T, T)
            alt_fft = torch.fft.rfft2(alt_tiles * win[None, None])

            diff_pow = (alt_fft - ref_fft).abs().square()  # (nx, 4, T, T//2+1)
            # Wiener shrinkage weight Az in [0, 1]: 1 = fully merge alt, 0 = reject ghost/motion
            np_b = noise_pow[:, None, None, None]
            az = (np_b / (diff_pow + np_b)).clamp(0.0, 1.0)
            # Weight = 1 - Az? Standard Hasinoff HDR+: diff_pow / (diff_pow + c*sigma^2) is the weight on REF (keep ref),
            # so weight on ALT is c*sigma^2 / (diff_pow + c*sigma^2)!
            # When alt == ref (pure noise), diff_pow ~ 2*sigma^2, weight -> c/(c+2) ~ 0.8-1.0 (merges!).
            # When motion/ghost occurs, diff_pow >> sigma^2, weight -> 0 (rejects!).
            merged_fft = merged_fft + az * alt_fft + (1.0 - az) * ref_fft
            tile_neff = tile_neff + az.mean(dim=(-3, -2, -1))

        merged_fft = merged_fft / float(n_frames)
        merged_tiles = torch.fft.irfft2(merged_fft, s=(tile_size, tile_size)) * win[None, None]
        for c in range(nx):
            x0 = int(xs[c].item())
            acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += merged_tiles[c]
            wsum[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += win * win

        eff_weight_sum += float(tile_neff.sum().item())
        eff_tile_count += nx

    merged = (acc / wsum.clamp_min(1e-6))[:, :h, :w].clamp(0.0, 1.0)
    n_eff = eff_weight_sum / max(1, eff_tile_count)
    return merged.permute(1, 2, 0).cpu().numpy().astype(np.float32), float(n_eff)
