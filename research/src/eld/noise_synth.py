"""PyTorch GPU-accelerated Samsung HP3 ELD physical noise synthesizer.

Supports both single-frame (n_eff = 1.0) and post-HDR+ multi-frame merged
residual noise (n_eff in [1.5, 8.0], variance scaled physically by 1/n_eff).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def _solve_separable_3tap_a(rho: float) -> float:
    """Solve rho = 2a(1-2a)/(1-4a+6a^2) for 1D kernel [a, 1-2a, a], rho in [0, 0.48]."""
    r = max(0.0, min(0.48, float(rho)))
    if r <= 1e-6:
        return 0.0
    disc = max(0.0, 1.0 - 2.0 * r * r)
    return (2.0 * r + 1.0 - math.sqrt(disc)) / (6.0 * r + 4.0)


class HP3ELDNoiseSynthesizer:
    def __init__(self, profile: dict, enable_spatial_corr: bool = True):
        self.profile = profile
        self.scale_dn = float(profile.get("scale_dn", 959.0))
        self.k_slope = float(profile["k_linear_dn"]["slope"])
        self.k_int = float(profile["k_linear_dn"]["intercept"])
        self.sr_a = float(profile["sigma_read_log_k_dn"]["a"])
        self.sr_b = float(profile["sigma_read_log_k_dn"]["b"])
        sr_quad = profile.get("sigma_read_quad_dn")
        if sr_quad is not None:
            self.sr_pre_e: float | None = float(sr_quad["sigma_pre_e"])
            self.sr_post_dn: float | None = float(sr_quad["sigma_post_dn"])
        else:
            self.sr_pre_e = None
            self.sr_post_dn = None
        self.srow_a = float(profile["sigma_row_log_k_dn"]["a"])
        self.srow_b = float(profile["sigma_row_log_k_dn"]["b"])
        self.tukey_lambda = float(profile.get("tukey_lambda_median", 0.14))

        # Spatial correlation & per-channel asymmetry (e.g. HP3 2.0x ISZ 4-in-1 Remosaic)
        self.spatial_autocorr_mean = float(profile.get("spatial_autocorr_mean", 0.0))
        self.use_spatial_corr = bool(enable_spatial_corr and self.spatial_autocorr_mean > 0.05)
        self.ch_k_scale: list[float] = [1.0, 1.0, 1.0, 1.0]
        self.ch_rho_x: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.ch_rho_y: list[float] = [0.0, 0.0, 0.0, 0.0]
        # Measured dark-frame read-noise spatial correlation on 2.0x ISZ (R/B ~ 0.17, G ~ 0.02)
        self.ch_read_rho: list[float] = [0.17, 0.02, 0.02, 0.18] if self.use_spatial_corr else [0.0] * 4

        if self.use_spatial_corr:
            ptcs = [
                p for p in profile.get("ptc_measurements", [])
                if not p.get("excluded_from_fit", False)
            ]
            k_ratios = [[], [], [], []]
            rx_list = [[], [], [], []]
            ry_list = [[], [], [], []]
            for p in ptcs:
                klf_ch = p.get("k_lf_per_ch")
                klf_m = float(p.get("k_lf_dn", 0.0))
                if klf_ch and len(klf_ch) == 4 and klf_m > 1e-8:
                    for c in range(4):
                        k_ratios[c].append(float(klf_ch[c]) / klf_m)
                rxc = p.get("rho_x1_per_ch")
                ryc = p.get("rho_y1_per_ch")
                if rxc and len(rxc) == 4:
                    for c in range(4):
                        rx_list[c].append(float(rxc[c]))
                if ryc and len(ryc) == 4:
                    for c in range(4):
                        ry_list[c].append(float(ryc[c]))
            if all(k_ratios):
                raw_s = [sorted(v)[len(v) // 2] for v in k_ratios]
                m_s = sum(raw_s) / 4.0
                self.ch_k_scale = [s / max(m_s, 1e-6) for s in raw_s]
            if all(rx_list):
                self.ch_rho_x = [sorted(v)[len(v) // 2] for v in rx_list]
            if all(ry_list):
                self.ch_rho_y = [sorted(v)[len(v) // 2] for v in ry_list]

    @classmethod
    def from_json(cls, path: Path, enable_spatial_corr: bool = True) -> "HP3ELDNoiseSynthesizer":
        return cls(json.loads(path.read_text(encoding="utf-8")), enable_spatial_corr=enable_spatial_corr)

    def get_params_dn(self, iso: float) -> tuple[float, float, float]:
        """Return (K_dn, sigma_read_dn, sigma_row_dn) at given ISO."""
        k = max(1e-4, self.k_slope * iso + self.k_int)
        if self.sr_pre_e is not None and self.sr_post_dn is not None:
            sr = max(1e-4, math.hypot(self.sr_pre_e * k, self.sr_post_dn))
        else:
            sr = max(1e-4, math.exp(self.sr_a * math.log(k) + self.sr_b))
        srow = max(1e-5, math.exp(self.srow_a * math.log(k) + self.srow_b))
        return k, sr, srow

    def ksigma_transform(
        self,
        img_01: torch.Tensor,
        iso: float,
        n_eff: float = 1.0,
        anchor_iso: float = 1600.0,
        inverse: bool = False,
    ) -> torch.Tensor:
        """HP3-specific k-Sigma transform accounting for post-merge N_eff."""
        k_s, sr_s, _ = self.get_params_dn(iso)
        k_a, sr_a, _ = self.get_params_dn(anchor_iso)
        # Multi-frame merge reduces variance by 1/N_eff -> equivalent single-frame K_eff = K / N_eff
        k_eff = max(1e-5, k_s / max(1.0, n_eff))
        var_eff = (sr_s ** 2) / max(1.0, n_eff)
        var_a = sr_a ** 2

        cvt_k = k_a / k_eff
        cvt_b = (var_eff / (k_eff ** 2) - var_a / (k_a ** 2)) * k_a

        x = img_01 * self.scale_dn
        if not inverse:
            y = x * cvt_k + cvt_b
        else:
            y = (x - cvt_b) / max(cvt_k, 1e-8)
        return y / self.scale_dn

    @staticmethod
    def _sample_tukey_lambda(shape: tuple[int, ...], lam: float, device: torch.device) -> torch.Tensor:
        """Sample standardized (unit-variance) Tukey-Lambda noise on GPU."""
        u = torch.empty(shape, device=device, dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5)
        if abs(lam) < 1e-3:
            z = torch.log(u / (1.0 - u))
        else:
            z = (u.pow(lam) - (1.0 - u).pow(lam)) / lam
        std = z.std().clamp_min(1e-6)
        return z / std

    @staticmethod
    def _apply_separable_spatial_corr(
        noise: torch.Tensor,
        rho_x: list[float],
        rho_y: list[float],
        preserve_pixel_var: bool = False,
    ) -> torch.Tensor:
        """Apply per-channel 3x3 separable correlation kernel [a, 1-2a, a] to zero-mean noise.

        When preserve_pixel_var=False (shot noise calibrated via low-freq PSD K_lf):
          kernel has DC gain = 1, so low-freq PSD stays exact while pixel variance drops to K_px.
        When preserve_pixel_var=True (read noise calibrated via pixel-level MAD sigma_read):
          kernel is L2-normalized so pixel std stays exact while introducing lag-1 correlation.
        """
        device = noise.device
        kernels = []
        for c in range(4):
            ax = _solve_separable_3tap_a(rho_x[c])
            ay = _solve_separable_3tap_a(rho_y[c])
            kx = torch.tensor([ax, 1.0 - 2.0 * ax, ax], device=device, dtype=torch.float32)
            ky = torch.tensor([ay, 1.0 - 2.0 * ay, ay], device=device, dtype=torch.float32)
            k2d = torch.outer(ky, kx)
            if preserve_pixel_var:
                norm = torch.sqrt((k2d * k2d).sum().clamp_min(1e-8))
                k2d = k2d / norm
            kernels.append(k2d)
        weight = torch.stack(kernels, dim=0).unsqueeze(1)  # (4, 1, 3, 3)
        padded = F.pad(noise, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, weight, groups=4)

    @torch.no_grad()
    def add_noise(
        self,
        clean_01: torch.Tensor,
        iso: float,
        n_eff: float = 1.0,
        add_quant: bool = False,
        jitter_corr: bool = False,
    ) -> torch.Tensor:
        """Synthesize HP3 ELD physical noise on clean (B, 4, H, W) linear [0, 1] tensor."""
        device = clean_01.device
        k_dn, sr_dn, srow_dn = self.get_params_dn(iso)
        n_eff_c = max(1.0, float(n_eff))

        # Effective gain & read/row noise after temporal merge of n_eff frames
        k_eff = k_dn / n_eff_c
        sr_eff = sr_dn / math.sqrt(n_eff_c)
        srow_eff = srow_dn / math.sqrt(n_eff_c)

        x_dn = clean_01.clamp(0.0, 1.0) * self.scale_dn

        if not self.use_spatial_corr:
            # 1. Poisson shot noise: E[e-] = x_dn / k_eff
            lam_e = (x_dn / max(k_eff, 1e-5)).clamp_min(0.0)
            shot_dn = torch.poisson(lam_e) * k_eff

            # 2. Heavy-tail read noise (Tukey-Lambda)
            read_noise = self._sample_tukey_lambda(tuple(x_dn.shape), self.tukey_lambda, device) * sr_eff
        else:
            # 1. Per-channel shot noise (R/B vs Gr/Gb asymmetry) + 3x3 remosaic spatial correlation
            k_scale = torch.tensor(self.ch_k_scale, device=device, dtype=torch.float32).view(1, 4, 1, 1)
            k_eff_ch = (k_eff * k_scale).clamp_min(1e-5)
            lam_e = (x_dn / k_eff_ch).clamp_min(0.0)
            shot_res = torch.poisson(lam_e) * k_eff_ch - x_dn

            rx = list(self.ch_rho_x)
            ry = list(self.ch_rho_y)
            if jitter_corr:
                # Generalize across ISO 100..6400 where G rho shifts between ~0.20 and ~0.35
                j_rb = random.uniform(-0.03, 0.03)
                j_g = random.uniform(-0.06, 0.04)
                deltas = [j_rb, j_g, j_g, j_rb]
                rx = [max(0.05, min(0.42, rx[c] + deltas[c])) for c in range(4)]
                ry = [max(0.05, min(0.42, ry[c] + deltas[c])) for c in range(4)]
            shot_res = self._apply_separable_spatial_corr(shot_res, rx, ry, preserve_pixel_var=False)
            shot_dn = x_dn + shot_res

            # 2. Heavy-tail read noise with dark-calibrated spatial correlation (pixel std preserved)
            read_white = self._sample_tukey_lambda(tuple(x_dn.shape), self.tukey_lambda, device) * sr_eff
            read_noise = self._apply_separable_spatial_corr(
                read_white, self.ch_read_rho, self.ch_read_rho, preserve_pixel_var=True
            )

        # 3. Row banding noise (per row, shared across width)
        b, c, h, w = x_dn.shape
        row_noise = torch.randn((b, c, h, 1), device=device, dtype=torch.float32) * srow_eff

        noisy_dn = shot_dn + read_noise + row_noise
        if add_quant:
            noisy_dn = torch.round(noisy_dn)

        return (noisy_dn / self.scale_dn).clamp(0.0, 1.0)
