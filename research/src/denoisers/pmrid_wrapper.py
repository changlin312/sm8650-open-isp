"""PyTorch wrapper for MegEngine/PMRID pretrained 4-ch Bayer RAW denoiser.

Handles exact GBRG -> RGGB phase conversion (vertical flip = zero border loss),
k-Sigma noise normalization, and post-merge N_eff noise scaling (Pitfall #3).
"""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import torch


class KSigma:
    """Official PMRID k-Sigma noise transform (from MegEngine/PMRID run_benchmark.py)."""

    def __init__(
        self,
        k_coeff: tuple[float, float] = (0.0005995267, 0.00868861),
        b_coeff: tuple[float, float, float] = (7.11772e-7, 6.514934e-4, 0.11492713),
        anchor: float = 1600.0,
        v: float = 959.0,
    ):
        self.k_fn = np.poly1d(k_coeff)
        self.s_fn = np.poly1d(b_coeff)
        self.anchor = anchor
        self.v = v

    def __call__(self, img_01: np.ndarray, iso: float, inverse: bool = False) -> np.ndarray:
        k = float(self.k_fn(iso))
        sigma = float(self.s_fn(iso))
        k_a = float(self.k_fn(self.anchor))
        sigma_a = float(self.s_fn(self.anchor))
        cvt_k = k_a / k
        cvt_b = (sigma / (k * k) - sigma_a / (k_a * k_a)) * k_a
        img = img_01 * self.v
        if not inverse:
            img = img * cvt_k + cvt_b
        else:
            img = (img - cvt_b) / cvt_k
        return img / self.v


class PMRIDDenoiser:
    def __init__(
        self,
        repo_dir: Path,
        device: torch.device | None = None,
        inp_scale: float = 256.0,
        ckpt_path: Path | None = None,
        eld_profile_path: Path | None = None,
    ):
        # Support either PMRID-Pytorch or PMRID-MegEngine checkout layout
        meg_dir = repo_dir.parent / "PMRID-MegEngine"
        if (meg_dir / "models" / "net_torch.py").exists() and (meg_dir / "models" / "torch_pretrained.ckp").exists():
            net_py = meg_dir / "models" / "net_torch.py"
            default_ckpt = meg_dir / "models" / "torch_pretrained.ckp"
        elif (repo_dir / "models" / "net_torch.py").exists() and (repo_dir / "models" / "torch_pretrained.ckp").exists():
            net_py = repo_dir / "models" / "net_torch.py"
            default_ckpt = repo_dir / "models" / "torch_pretrained.ckp"
        else:
            raise FileNotFoundError(f"PMRID net_torch.py / torch_pretrained.ckp not found near {repo_dir}")

        chosen_ckpt = ckpt_path if ckpt_path is not None else default_ckpt
        if not chosen_ckpt.exists():
            raise FileNotFoundError(f"PMRID checkpoint not found: {chosen_ckpt}")

        spec = importlib.util.spec_from_file_location("pmrid_net_torch", str(net_py))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = mod.Network().to(self.device)
        state = torch.load(str(chosen_ckpt), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Convert numpy arrays to torch tensors if pickled from MegEngine/NumPy
        torch_state = {}
        for k, v in state.items():
            if isinstance(v, np.ndarray):
                torch_state[k] = torch.from_numpy(v.copy())
            elif torch.is_tensor(v):
                torch_state[k] = v
            else:
                torch_state[k] = torch.tensor(v)
        self.net.load_state_dict(torch_state, strict=True)
        self.net.eval()

        self.ksigma = KSigma()
        self.eld_synth = None
        if eld_profile_path is not None:
            from eld.noise_synth import HP3ELDNoiseSynthesizer
            self.eld_synth = HP3ELDNoiseSynthesizer.from_json(eld_profile_path)
        self.inp_scale = inp_scale
        self.ckpt_path = chosen_ckpt

    @torch.no_grad()
    def denoise_bayer_tile(
        self,
        bayer_tile: np.ndarray,
        iso_eff: float,
        cfa: str = "GBRG",
        raw_iso: float | None = None,
        n_eff: float = 1.0,
    ) -> np.ndarray:
        """Denoise an even-sized (H, W) linear [0, 1] Bayer tile -> same shape & CFA."""
        # Convert to RGGB phase cleanly (zero border loss)
        if cfa == "GBRG":
            rggb_bayer = np.ascontiguousarray(bayer_tile[::-1, :])
        elif cfa == "BGGR":
            rggb_bayer = np.ascontiguousarray(bayer_tile[::-1, ::-1])
        elif cfa == "GRBG":
            rggb_bayer = np.ascontiguousarray(bayer_tile[:, ::-1])
        elif cfa == "RGGB":
            rggb_bayer = np.ascontiguousarray(bayer_tile)
        else:
            raise ValueError(f"Unsupported CFA: {cfa}")

        h, w = rggb_bayer.shape
        rggb = (
            rggb_bayer.reshape(h // 2, 2, w // 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(h // 2, w // 2, 4)
        )
        rggb = np.clip(rggb, 0.0, 1.0)
        h2, w2 = rggb.shape[:2]
        # Pad half-res dims to multiple of 32
        pad_h = (32 - (h2 % 32)) % 32
        pad_w = (32 - (w2 % 32)) % 32
        if pad_h or pad_w:
            rggb = np.pad(rggb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

        if self.eld_synth is not None:
            iso_arg = float(raw_iso) if raw_iso is not None else float(iso_eff)
            t_rggb = torch.from_numpy(rggb.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
            t_in = self.eld_synth.ksigma_transform(t_rggb, iso=iso_arg, n_eff=n_eff, inverse=False) * self.inp_scale
            t_pred = self.net(t_in) / self.inp_scale
            t_out_lin = self.eld_synth.ksigma_transform(t_pred, iso=iso_arg, n_eff=n_eff, inverse=True)
            out_rggb = t_out_lin[0].cpu().numpy().transpose(1, 2, 0)
        else:
            inp_k = self.ksigma(rggb, iso_eff, inverse=False) * self.inp_scale
            t_in = torch.from_numpy(inp_k.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
            t_out = self.net(t_in)[0].cpu().numpy().transpose(1, 2, 0) / self.inp_scale
            out_rggb = self.ksigma(t_out, iso_eff, inverse=True)

        out_rggb = out_rggb[:h2, :w2]
        out_rggb = np.clip(out_rggb, 0.0, 1.0)

        out_bayer = (
            out_rggb.reshape(h2, w2, 2, 2)
            .transpose(0, 2, 1, 3)
            .reshape(h, w)
        )
        if cfa == "GBRG":
            return np.ascontiguousarray(out_bayer[::-1, :])
        if cfa == "BGGR":
            return np.ascontiguousarray(out_bayer[::-1, ::-1])
        if cfa == "GRBG":
            return np.ascontiguousarray(out_bayer[:, ::-1])
        return out_bayer
