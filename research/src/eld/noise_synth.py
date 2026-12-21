"""PyTorch GPU-accelerated Samsung HP3 ELD physical noise synthesizer.

Supports both single-frame (n_eff = 1.0) and post-HDR+ multi-frame merged
residual noise (n_eff in [1.5, 8.0], variance scaled physically by 1/n_eff).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch


class HP3ELDNoiseSynthesizer:
    def __init__(self, profile: dict):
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

    @classmethod
    def from_json(cls, path: Path) -> "HP3ELDNoiseSynthesizer":
        return cls(json.loads(path.read_text(encoding="utf-8")))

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

    @torch.no_grad()
    def add_noise(
        self,
        clean_01: torch.Tensor,
        iso: float,
        n_eff: float = 1.0,
        add_quant: bool = False,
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

        # 1. Poisson shot noise: E[e-] = x_dn / k_eff
        lam_e = (x_dn / max(k_eff, 1e-5)).clamp_min(0.0)
        shot_dn = torch.poisson(lam_e) * k_eff

        # 2. Heavy-tail read noise (Tukey-Lambda)
        read_noise = self._sample_tukey_lambda(tuple(x_dn.shape), self.tukey_lambda, device) * sr_eff

        # 3. Row banding noise (per row, shared across width)
        b, c, h, w = x_dn.shape
        row_noise = torch.randn((b, c, h, 1), device=device, dtype=torch.float32) * srow_eff

        noisy_dn = shot_dn + read_noise + row_noise
        if add_quant:
            noisy_dn = torch.round(noisy_dn)

        return (noisy_dn / self.scale_dn).clamp(0.0, 1.0)
