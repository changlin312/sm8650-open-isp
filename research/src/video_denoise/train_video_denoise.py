#!/usr/bin/env python3
"""Stage 2A (FP32) + Stage 2B (Recursive QAT, zero_point=128) training & validation
for VideoDenoiseNetV1 c24_nhwc Residual-Delta (D=0.15) in BT.2020 HLG10 domain.

Design:
  - Model: c24_nhwc (channels=(24,48,96), mid_blocks=2, residual_mode=True, max_delta=0.15)
  - I/O: PixelUnshuffle(2) packed [B, 12, H/2, W/2], external y_t = clamp(x_t + delta, 0, 1)
  - Quantization contract (Stage 2B QAT & QNN export):
      input_curr, input_prev: uint8, scale = 1/255, zero_point = 0, range [0, 1]
      delta (output_curr)   : uint8, scale = 0.15/127, zero_point = 128 (exact 0.0 -> 128!)
  - Dataset: T=5 frame clips (256x256 RGB) dynamically generated from:
      70% DIV2K_train_HR (unprocessed -> HP3 Linear Camera RGB)
      20% Real HP3 2x2 superpixel clean GT (hp3_clean_gt_v1)
      10% Synthetic dark smooth-gradient clips (HLG10 [0.02..0.25], anti-banding)
  - Forward ISP on GPU: HP3 ELD noise (n_eff=1.0) -> Malvar 5x5 -> WB -> BT.2020 -> HNCS -> HLG10
  - Loss: multi-frame weighted Charbonnier + 0.25*MSGrad + 0.20*ChromaL1 + 0.35*TempConsistency
  - Validation: 12 fixed realistic HP3 HLG10 clips + 10-frame dark smooth-gradient audit
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.video_denoise_v1 import VideoDenoiseNetV1
from eld.finetune_pmrid_hp3 import multiscale_gradient_l1
from eld.noise_synth import HP3ELDNoiseSynthesizer
from jdd.unprocess import (
    load_hp3_color_matrix1,
    mosaic_rggb_4ch_torch,
    unprocess_srgb_to_hp3_cam,
)
from video_denoise.isp_hlg_torch import (
    bt2020_rgb_to_ycbcr_torch,
    cam_to_bt2020_hlg10_torch,
    malvar_5x5_demosaic_rggb_torch,
    pack_unshuffle2,
    unpack_shuffle2,
)


def ste_fake_quant_u8(x: torch.Tensor, scale: float, zp: int) -> torch.Tensor:
    """Straight-through estimator fake quantization to uint8 [0, 255]."""
    q = torch.round(x / scale + float(zp)).clamp(0.0, 255.0)
    x_q = (q - float(zp)) * scale
    return x + (x_q - x).detach()


def ste_fake_quant_minmax_u8(x: torch.Tensor, r_min: torch.Tensor, r_max: torch.Tensor) -> torch.Tensor:
    """STE fake quant for internal conv activations using running min/max."""
    span = (r_max - r_min).clamp_min(1e-5)
    scale = span / 255.0
    zp = torch.round(-r_min / scale).clamp(0.0, 255.0)
    q = torch.round(x / scale + zp).clamp(0.0, 255.0)
    x_q = (q - zp) * scale
    return x + (x_q - x).detach()


class ActivationQATManager:
    """Lightweight hook-based uint8 STE fake-quant for internal Conv2d/ConvTranspose2d outputs."""

    def __init__(self, model: nn.Module, momentum: float = 0.05) -> None:
        self.model = model
        self.momentum = float(momentum)
        self.enabled = False
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.ranges: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.initialized: set[str] = set()
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                # Skip final res_out because delta uses exact locked zp=128 quantization outside
                if name == "res_out.pw":
                    continue
                self.handles.append(mod.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def _hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return out
            cur_min = out.detach().amin()
            cur_max = out.detach().amax()
            if name not in self.initialized:
                self.ranges[name] = (cur_min.clone(), cur_max.clone())
                self.initialized.add(name)
            elif self.model.training:
                old_min, old_max = self.ranges[name]
                new_min = old_min * (1.0 - self.momentum) + cur_min * self.momentum
                new_max = old_max * (1.0 - self.momentum) + cur_max * self.momentum
                self.ranges[name] = (new_min, new_max)
            r_min, r_max = self.ranges[name]
            return ste_fake_quant_minmax_u8(out, r_min, r_max)

        return _hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps * eps).mean()


def chroma_loss_bt2020(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    py = bt2020_rgb_to_ycbcr_torch(pred)[:, 1:]
    ty = bt2020_rgb_to_ycbcr_torch(target)[:, 1:]
    return torch.sqrt((py - ty) ** 2 + eps * eps).mean()


def psnr_01(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(((pred - target) ** 2).mean().item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _make_dark_gradient_clip(h: int, w: int, num_frames: int, pan: bool = False) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Create a smooth dark gradient linear camera RGB clip corresponding to HLG10 [0.02..0.25]."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    # In HLG linear-ish camera domain, values ~[0.0005 .. 0.045] map to HLG10 [0.02 .. 0.25]
    angle = random.uniform(0.0, math.pi * 2.0)
    ca, sa = math.cos(angle), math.sin(angle)
    base_lo = random.uniform(0.0006, 0.004)
    base_hi = random.uniform(0.012, 0.055)
    # Slight color tint (night sky blue / warm wall / neutral dark gray)
    tint = random.choice([
        (0.75, 1.0, 1.25),  # cool night sky
        (1.15, 1.0, 0.80),  # warm indoor wall
        (1.00, 1.0, 1.00),  # neutral gray ramp
    ])
    wb = (2.01, 1.0, 1.66)
    frames = np.empty((num_frames, 3, h, w), dtype=np.float32)
    dx = random.uniform(-2.0, 2.0) if pan else 0.0
    dy = random.uniform(-1.5, 1.5) if pan else 0.0
    for t in range(num_frames):
        u = (xx - 0.5 + dx * t / max(1, w)) * ca + (yy - 0.5 + dy * t / max(1, h)) * sa + 0.5
        u = np.clip(u, 0.0, 1.0)
        lin = base_lo + (base_hi - base_lo) * (u ** 1.3)
        frames[t, 0] = np.clip((lin * tint[0]) / wb[0], 0.0, 0.98)
        frames[t, 1] = np.clip((lin * tint[1]) / wb[1], 0.0, 0.98)
        frames[t, 2] = np.clip((lin * tint[2]) / wb[2], 0.0, 0.98)
    return frames, wb


def _make_sequence_from_still(
    img_chw: np.ndarray,
    patch: int,
    num_frames: int,
    mode: str | None = None,
) -> np.ndarray:
    """Build a T-frame (T, 3, patch, patch) motion sequence from a larger (3, H, W) image."""
    _, h, w = img_chw.shape
    margin = 24
    # If image is too small for margin, pad via reflect
    if h < patch + 2 * margin or w < patch + 2 * margin:
        ph = max(0, patch + 2 * margin - h)
        pw = max(0, patch + 2 * margin - w)
        img_chw = np.pad(img_chw, ((0, 0), (0, ph), (0, pw)), mode="reflect")
        _, h, w = img_chw.shape

    y0 = random.randint(margin, h - patch - margin)
    x0 = random.randint(margin, w - patch - margin)

    if mode is None:
        r = random.random()
        if r < 0.35:
            mode = "static"
        elif r < 0.65:
            mode = "pan"
        elif r < 0.90:
            mode = "fg"
        else:
            mode = "cut"

    seq = np.empty((num_frames, 3, patch, patch), dtype=np.float32)

    if mode == "static":
        for t in range(num_frames):
            jy = random.randint(-2, 2) if t > 0 else 0
            jx = random.randint(-2, 2) if t > 0 else 0
            seq[t] = img_chw[:, y0 + jy : y0 + jy + patch, x0 + jx : x0 + jx + patch]
    elif mode == "pan":
        vx = random.uniform(-4.0, 4.0)
        vy = random.uniform(-4.0, 4.0)
        for t in range(num_frames):
            ox = int(round(np.clip(x0 + vx * t, 0, w - patch)))
            oy = int(round(np.clip(y0 + vy * t, 0, h - patch)))
            seq[t] = img_chw[:, oy : oy + patch, ox : ox + patch]
    elif mode == "fg":
        # Static/jittering background + independently moving foreground occluder patch
        fg_s = random.randint(patch // 4, patch // 2)
        fg_y_src = random.randint(0, max(0, h - fg_s))
        fg_x_src = random.randint(0, max(0, w - fg_s))
        fg_patch = img_chw[:, fg_y_src : fg_y_src + fg_s, fg_x_src : fg_x_src + fg_s].copy()
        # Soft feathered mask
        wy = np.hanning(fg_s).astype(np.float32)
        wx = np.hanning(fg_s).astype(np.float32)
        mask = np.clip(np.outer(wy, wx) * 2.5, 0.0, 1.0)[None, :, :]
        fy0 = random.randint(0, patch - fg_s)
        fx0 = random.randint(0, patch - fg_s)
        fvx = random.choice([-1, 1]) * random.uniform(6.0, 18.0)
        fvy = random.uniform(-6.0, 6.0)
        for t in range(num_frames):
            bg = img_chw[:, y0 : y0 + patch, x0 : x0 + patch].copy()
            fx = int(round(np.clip(fx0 + fvx * t, 0, patch - fg_s)))
            fy = int(round(np.clip(fy0 + fvy * t, 0, patch - fg_s)))
            bg[:, fy : fy + fg_s, fx : fx + fg_s] = (
                bg[:, fy : fy + fg_s, fx : fx + fg_s] * (1.0 - mask) + fg_patch * mask
            )
            seq[t] = bg
    else:  # scene cut
        cut_t = random.randint(1, num_frames - 1)
        y1 = random.randint(0, h - patch)
        x1 = random.randint(0, w - patch)
        for t in range(num_frames):
            if t < cut_t:
                seq[t] = img_chw[:, y0 : y0 + patch, x0 : x0 + patch]
            else:
                seq[t] = img_chw[:, y1 : y1 + patch, x1 : x1 + patch]

    return seq


class VideoSeqDataset(Dataset):
    """Dynamic T-frame HP3 Linear Camera RGB sequence generator."""

    def __init__(
        self,
        div2k_pngs: list[Path],
        hp3_npys: list[Path],
        cm1: np.ndarray,
        patch_size: int = 256,
        num_frames: int = 5,
        samples_per_epoch: int = 512,
        hp3_ratio: float = 0.20,
        grad_ratio: float = 0.10,
    ) -> None:
        self.div2k_pngs = list(div2k_pngs)
        self.hp3_imgs = [np.load(p).astype(np.float32) for p in hp3_npys]
        self.cm1 = cm1.astype(np.float32)
        self.patch = int(patch_size)
        self.num_frames = int(num_frames)
        self.samples_per_epoch = int(samples_per_epoch)
        self.hp3_ratio = float(hp3_ratio)
        self.grad_ratio = float(grad_ratio)
        self._cache: dict[Path, np.ndarray] = {}
        self._max_cache = 64

    def _load_div2k(self, path: Path) -> np.ndarray:
        img = self._cache.get(path)
        if img is None:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read {path}")
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(self._cache) >= self._max_cache:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = img
        return img

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = random.random()
        if r < self.grad_ratio:
            seq, wb = _make_dark_gradient_clip(self.patch, self.patch, self.num_frames, pan=(random.random() < 0.4))
            return torch.from_numpy(seq), torch.tensor(wb, dtype=torch.float32)

        if self.hp3_imgs and r < (self.grad_ratio + self.hp3_ratio):
            img = random.choice(self.hp3_imgs)
            seq = _make_sequence_from_still(img, self.patch, self.num_frames)
            if random.random() < 0.5:
                seq = seq[:, :, :, ::-1].copy()
            if random.random() < 0.5:
                seq = seq[:, :, ::-1, :].copy()
            seq = np.clip(seq * random.uniform(0.55, 1.45), 0.0, 0.98)
            wb = np.array([2.01, 1.0, 1.66], dtype=np.float32)
            return torch.from_numpy(seq), torch.from_numpy(wb)

        # DIV2K unprocessed to HP3 Linear Camera RGB (crop a local window first for speed)
        path = random.choice(self.div2k_pngs)
        img_u8 = self._load_div2k(path)
        h, w, _ = img_u8.shape
        win = self.patch + 64
        if h > win and w > win:
            wy = random.randint(0, h - win)
            wx = random.randint(0, w - win)
            sub = img_u8[wy : wy + win, wx : wx + win]
        else:
            sub = img_u8
        if random.random() < 0.5:
            sub = sub[:, ::-1, :]
        if random.random() < 0.5:
            sub = sub[::-1, :, :]
        cam_chw, wb = unprocess_srgb_to_hp3_cam(sub, cm1=self.cm1)
        seq = _make_sequence_from_still(cam_chw, self.patch, self.num_frames)
        return torch.from_numpy(seq), torch.tensor(wb, dtype=torch.float32)


def synthesize_hlg10_pair_batch(
    gt_cam_seq: torch.Tensor,
    wb_gains: torch.Tensor,
    eld_synth: HP3ELDNoiseSynthesizer,
    iso_list: list[float] | None = None,
    exp_gain_list: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert (B, T, 3, H, W) Linear Camera RGB -> (gt_hlg, noisy_hlg) in [0, 1] BT.2020 HLG10."""
    b, t_len, _, h, w = gt_cam_seq.shape
    dev = gt_cam_seq.device
    gt_hlg = gt_cam_seq.new_empty((b, t_len, 3, h, w))
    noisy_hlg = gt_cam_seq.new_empty((b, t_len, 3, h, w))

    for i in range(b):
        if iso_list is not None:
            iso = float(iso_list[i])
        else:
            u = random.random()
            if u < 0.15:
                iso = random.uniform(100.0, 250.0)
            elif u < 0.65:
                iso = random.uniform(400.0, 1600.0)
            else:
                iso = random.uniform(1600.0, 6400.0)
        exp_g = float(exp_gain_list[i]) if exp_gain_list is not None else random.uniform(0.45, 0.72)

        cam_i = gt_cam_seq[i]  # (T, 3, H, W)
        rggb_clean = mosaic_rggb_4ch_torch(cam_i)  # (T, 4, H/2, W/2)
        # Inject independent physical HP3 ELD noise per frame
        rggb_noisy = eld_synth.add_noise(rggb_clean, iso=iso, n_eff=1.0).clamp(0.0, 1.0)
        cam_clean_dm = malvar_5x5_demosaic_rggb_torch(rggb_clean)
        cam_noisy_dm = malvar_5x5_demosaic_rggb_torch(rggb_noisy)
        wb_i = wb_gains[i]
        gt_hlg[i] = cam_to_bt2020_hlg10_torch(cam_clean_dm, wb_i, exposure_gain=exp_g)
        noisy_hlg[i] = cam_to_bt2020_hlg10_torch(cam_noisy_dm, wb_i, exposure_gain=exp_g)

    return gt_hlg.to(dev), noisy_hlg.to(dev)


def build_fixed_val_suite(
    val_pngs: list[Path],
    cm1: np.ndarray,
    eld_synth: HP3ELDNoiseSynthesizer,
    device: torch.device,
    patch: int = 256,
) -> tuple[list[dict], list[dict]]:
    """Build deterministic realistic validation clips (12 clips) + 10-frame dark gradient clips (2 clips)."""
    rng_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    val_clips: list[dict] = []
    configs = [
        (400.0, "static"), (400.0, "pan"), (400.0, "fg"),
        (1600.0, "static"), (1600.0, "pan"), (1600.0, "fg"),
        (3200.0, "static"), (3200.0, "pan"), (3200.0, "fg"),
        (6400.0, "static"), (6400.0, "pan"), (6400.0, "fg"),
    ]
    for i, (iso, mode) in enumerate(configs):
        p = val_pngs[i % len(val_pngs)]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cam_chw, wb = unprocess_srgb_to_hp3_cam(rgb_u8, cm1=cm1, fixed_params=(2.01, 1.66, 0.72))
        seq = _make_sequence_from_still(cam_chw, patch, num_frames=5, mode=mode)
        gt_cam = torch.from_numpy(seq).unsqueeze(0).to(device)
        wb_t = torch.tensor([wb], dtype=torch.float32, device=device)
        with torch.no_grad():
            gt_hlg, noisy_hlg = synthesize_hlg10_pair_batch(
                gt_cam, wb_t, eld_synth, iso_list=[iso], exp_gain_list=[0.56]
            )
        val_clips.append({
            "name": f"iso{int(iso)}_{mode}",
            "iso": iso,
            "mode": mode,
            "gt": gt_hlg[0].cpu(),
            "noisy": noisy_hlg[0].cpu(),
        })

    # 10-frame dark smooth-gradient anti-banding & DC-drift audit clips
    grad_clips: list[dict] = []
    for iso, pan in [(1600.0, False), (3200.0, True)]:
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, patch, dtype=np.float32),
            np.linspace(0.0, 1.0, patch, dtype=np.float32),
            indexing="ij",
        )
        frames = np.empty((10, 3, patch, patch), dtype=np.float32)
        wb = (2.01, 1.0, 1.66)
        for t in range(10):
            shift = (t * 1.5 / patch) if pan else 0.0
            u = np.clip(xx * 0.85 + yy * 0.15 - shift, 0.0, 1.0)
            lin = 0.001 + 0.032 * (u ** 1.35)
            frames[t, 0] = np.clip((lin * 0.90) / wb[0], 0.0, 0.98)
            frames[t, 1] = np.clip(lin / wb[1], 0.0, 0.98)
            frames[t, 2] = np.clip((lin * 1.12) / wb[2], 0.0, 0.98)
        gt_cam = torch.from_numpy(frames).unsqueeze(0).to(device)
        wb_t = torch.tensor([wb], dtype=torch.float32, device=device)
        with torch.no_grad():
            gt_hlg, noisy_hlg = synthesize_hlg10_pair_batch(
                gt_cam, wb_t, eld_synth, iso_list=[iso], exp_gain_list=[0.56]
            )
        grad_clips.append({
            "name": f"darkgrad_iso{int(iso)}_{'pan' if pan else 'static'}",
            "iso": iso,
            "pan": pan,
            "gt": gt_hlg[0].cpu(),
            "noisy": noisy_hlg[0].cpu(),
        })

    random.setstate(rng_state)
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)
    return val_clips, grad_clips


@torch.no_grad()
def evaluate_suite(
    model: VideoDenoiseNetV1,
    val_clips: list[dict],
    grad_clips: list[dict],
    device: torch.device,
    quantize_io_delta: bool = False,
    max_delta: float = 0.15,
    save_crops_dir: Path | None = None,
    tag: str = "fp32",
) -> dict:
    model.eval()
    delta_scale = max_delta / 127.0
    io_scale = 1.0 / 255.0

    def _run_seq(noisy_seq: torch.Tensor) -> torch.Tensor:
        t_len = noisy_seq.shape[0]
        outs = []
        y_prev = noisy_seq[0:1]
        for t in range(t_len):
            x_t = noisy_seq[t : t + 1]
            p_curr = pack_unshuffle2(x_t)
            p_prev = pack_unshuffle2(y_prev)
            if quantize_io_delta:
                p_curr = ste_fake_quant_u8(p_curr, io_scale, 0)
                p_prev = ste_fake_quant_u8(p_prev, io_scale, 0)
            delta_p = model(p_curr, p_prev)
            if quantize_io_delta:
                delta_p = ste_fake_quant_u8(delta_p, delta_scale, 128)
            delta_rgb = unpack_shuffle2(delta_p)
            y_t = torch.clamp(x_t + delta_rgb, 0.0, 1.0)
            outs.append(y_t)
            y_prev = y_t
        return torch.cat(outs, dim=0)

    noisy_psnrs, out_psnrs = [], []
    per_clip = []
    for clip in val_clips:
        gt = clip["gt"].to(device)
        noisy = clip["noisy"].to(device)
        pred = _run_seq(noisy)
        # Evaluate steady-state frames t=1..4
        pn = psnr_01(noisy[1:], gt[1:])
        po = psnr_01(pred[1:], gt[1:])
        noisy_psnrs.append(pn)
        out_psnrs.append(po)
        per_clip.append({"name": clip["name"], "noisy_psnr": round(pn, 3), "pred_psnr": round(po, 3)})

    grad_stats = []
    for gclip in grad_clips:
        gt = gclip["gt"].to(device)
        noisy = gclip["noisy"].to(device)
        pred = _run_seq(noisy)
        pn = psnr_01(noisy[2:], gt[2:])
        po = psnr_01(pred[2:], gt[2:])
        diff9 = pred[9] - gt[9]
        dc_mean = float(diff9.mean().item())
        dc_rgb = [round(float(diff9[c].mean().item()), 6) for c in range(3)]
        res_std = float(diff9.std().item())
        noisy_std = float((noisy[9] - gt[9]).std().item())
        grad_stats.append({
            "name": gclip["name"],
            "noisy_psnr": round(pn, 3),
            "pred_psnr": round(po, 3),
            "dc_drift_f9": round(dc_mean, 6),
            "dc_drift_rgb_f9": dc_rgb,
            "noise_std_noisy": round(noisy_std, 6),
            "noise_std_pred": round(res_std, 6),
        })
        if save_crops_dir is not None:
            save_crops_dir.mkdir(parents=True, exist_ok=True)
            # Save side-by-side 4x-boosted dark gradient strip: [noisy | pred | gt]
            def _to_u8_boost(t_chw: torch.Tensor) -> np.ndarray:
                arr = np.clip(t_chw.cpu().numpy().transpose(1, 2, 0) * 4.0, 0.0, 1.0)
                return cv2.cvtColor((arr * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

            strip = np.concatenate([_to_u8_boost(noisy[9]), _to_u8_boost(pred[9]), _to_u8_boost(gt[9])], axis=1)
            cv2.imwrite(str(save_crops_dir / f"{gclip['name']}_{tag}_4x.png"), strip)

    return {
        "tag": tag,
        "val_noisy_psnr": round(float(np.mean(noisy_psnrs)), 3),
        "val_pred_psnr": round(float(np.mean(out_psnrs)), 3),
        "val_gain_db": round(float(np.mean(out_psnrs) - np.mean(noisy_psnrs)), 3),
        "per_clip": per_clip,
        "grad_stats": grad_stats,
    }


def forward_clip_loss(
    model: VideoDenoiseNetV1,
    gt_hlg: torch.Tensor,
    noisy_hlg: torch.Tensor,
    quantize_io_delta: bool = False,
    max_delta: float = 0.15,
    motion_weight: float = 4.0,
) -> tuple[torch.Tensor, float]:
    """Unroll T-frame recursive denoising with motion-weighted anti-ghosting loss."""
    b, t_len, _, _, _ = gt_hlg.shape
    w_t = [0.8, 0.9, 1.0, 1.2, 1.4]
    if t_len != len(w_t):
        w_t = [1.0] * t_len
    delta_scale = max_delta / 127.0
    io_scale = 1.0 / 255.0

    preds: list[torch.Tensor] = []
    w_mots: list[torch.Tensor | None] = [None]
    y_prev = noisy_hlg[:, 0]
    total_loss = gt_hlg.new_zeros(())
    w_sum = 0.0

    for t in range(t_len):
        x_t = noisy_hlg[:, t]
        g_t = gt_hlg[:, t]
        p_curr = pack_unshuffle2(x_t)
        p_prev = pack_unshuffle2(y_prev)
        if quantize_io_delta:
            p_curr = ste_fake_quant_u8(p_curr, io_scale, 0)
            p_prev = ste_fake_quant_u8(p_prev, io_scale, 0)
        delta_p = model(p_curr, p_prev)
        if quantize_io_delta:
            delta_p = ste_fake_quant_u8(delta_p, delta_scale, 128)
        delta_rgb = unpack_shuffle2(delta_p)
        y_t = torch.clamp(x_t + delta_rgb, 0.0, 1.0)
        preds.append(y_t)
        y_prev = y_t

        wt = w_t[t]
        if t >= 1 and motion_weight > 0.0:
            m_t = (g_t - gt_hlg[:, t - 1]).abs().mean(dim=1, keepdim=True)
            w_mot = 1.0 + float(motion_weight) * torch.clamp(m_t / 0.05, 0.0, 1.0)
            w_mots.append(w_mot)
            l_charb = (w_mot * torch.sqrt((y_t - g_t) ** 2 + 1e-6)).mean()
        else:
            if t >= 1:
                w_mots.append(None)
            l_charb = charbonnier_loss(y_t, g_t)

        l_frame = (
            l_charb
            + 0.25 * multiscale_gradient_l1(y_t, g_t, scales=3)
            + 0.20 * chroma_loss_bt2020(y_t, g_t)
        )
        total_loss = total_loss + wt * l_frame
        w_sum += wt

    total_loss = total_loss / max(w_sum, 1e-6)

    # Anti-flicker & motion-weighted anti-ghosting temporal consistency loss
    if t_len > 1:
        t_loss = gt_hlg.new_zeros(())
        for t in range(1, t_len):
            d_pred = preds[t] - preds[t - 1]
            d_gt = gt_hlg[:, t] - gt_hlg[:, t - 1]
            wm = w_mots[t]
            if wm is not None:
                t_loss = t_loss + (wm * torch.sqrt((d_pred - d_gt) ** 2 + 1e-6)).mean()
            else:
                t_loss = t_loss + charbonnier_loss(d_pred, d_gt)
        total_loss = total_loss + 0.35 * (t_loss / float(t_len - 1))

    with torch.no_grad():
        psnr = psnr_01(preds[-1], gt_hlg[:, -1])
    return total_loss, psnr


def run_stage(
    stage_name: str,
    model: VideoDenoiseNetV1,
    loader: DataLoader,
    eld_synth: HP3ELDNoiseSynthesizer,
    val_clips: list[dict],
    grad_clips: list[dict],
    device: torch.device,
    epochs: int,
    lr_start: float,
    lr_end: float,
    ckpt_best_path: Path,
    quantize_io_delta: bool,
    max_delta: float,
    motion_weight: float = 4.0,
    qat_mgr: ActivationQATManager | None = None,
    save_crops_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_end)
    ema_model = copy.deepcopy(model).eval()
    ema_decay = 0.99
    best_psnr = -1.0
    best_metrics: dict = {}
    history: list[dict] = []

    if qat_mgr is not None:
        qat_mgr.enabled = quantize_io_delta

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_acc = 0.0
        psnr_acc = 0.0
        n_batches = 0

        for gt_cam_seq, wb_batch in loader:
            gt_cam_seq = gt_cam_seq.to(device, non_blocking=True)
            wb_batch = wb_batch.to(device, non_blocking=True)
            with torch.no_grad():
                gt_hlg, noisy_hlg = synthesize_hlg10_pair_batch(gt_cam_seq, wb_batch, eld_synth)

            opt.zero_grad(set_to_none=True)
            loss, tr_psnr = forward_clip_loss(
                model,
                gt_hlg,
                noisy_hlg,
                quantize_io_delta=quantize_io_delta,
                max_delta=max_delta,
                motion_weight=motion_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)

            loss_acc += float(loss.item())
            psnr_acc += tr_psnr
            n_batches += 1

        sched.step()
        dt = time.time() - t0
        cur_lr = sched.get_last_lr()[0]

        do_val = (ep == 1 or ep == epochs or ep % 5 == 0)
        val_info = ""
        if do_val:
            eval_net = model if quantize_io_delta else ema_model
            vm = evaluate_suite(
                eval_net, val_clips, grad_clips, device,
                quantize_io_delta=quantize_io_delta, max_delta=max_delta,
                tag=f"{stage_name}_ep{ep}",
            )
            v_psnr = vm["val_pred_psnr"]
            g0 = vm["grad_stats"][0]
            val_info = (
                f" | val={v_psnr:.2f}dB (+{vm['val_gain_db']:.2f}) "
                f"| grad_dc={g0['dc_drift_f9']:+.5f}"
            )
            if v_psnr > best_psnr:
                best_psnr = v_psnr
                best_metrics = vm
                ckpt_best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": eval_net.state_dict(),
                        "channels": eval_net.channels,
                        "num_mid_blocks": eval_net.num_mid_blocks,
                        "residual_mode": eval_net.residual_mode,
                        "max_delta": eval_net.max_delta,
                        "epoch": ep,
                        "val_psnr": v_psnr,
                        "val_gain_db": vm["val_gain_db"],
                        "stage": stage_name,
                    },
                    str(ckpt_best_path),
                )
            history.append({
                "epoch": ep,
                "loss": round(loss_acc / max(1, n_batches), 5),
                "train_psnr": round(psnr_acc / max(1, n_batches), 3),
                "val_psnr": v_psnr,
                "val_gain_db": vm["val_gain_db"],
                "grad_dc_f9": g0["dc_drift_f9"],
            })

        print(
            f"[{stage_name}] ep={ep:02d}/{epochs} loss={loss_acc/max(1,n_batches):.5f} "
            f"tr_psnr={psnr_acc/max(1,n_batches):.2f}dB lr={cur_lr:.2e} {dt:.1f}s{val_info}",
            flush=True,
        )

    # Final crop dump using best checkpoint
    if save_crops_dir is not None and ckpt_best_path.exists():
        ck = torch.load(str(ckpt_best_path), map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"], strict=True)
        best_metrics = evaluate_suite(
            model, val_clips, grad_clips, device,
            quantize_io_delta=quantize_io_delta, max_delta=max_delta,
            save_crops_dir=save_crops_dir, tag=stage_name,
        )
    return best_metrics, history


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=str, default="24,48,96")
    parser.add_argument("--mid-blocks", type=int, default=2)
    parser.add_argument("--max-delta", type=float, default=0.15)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--epochs-fp32", type=int, default=45)
    parser.add_argument("--epochs-qat", type=int, default=15)
    parser.add_argument("--lr-fp32", type=float, default=1e-3)
    parser.add_argument("--lr-qat", type=float, default=2e-4)
    parser.add_argument("--motion-weight", type=float, default=4.0)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "video_denoise_v1")
    parser.add_argument("--crops-dir", type=Path, default=REPO_ROOT / "reports" / "video_denoise_v1_crops")
    parser.add_argument("--skip-fp32", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ch = tuple(int(x.strip()) for x in args.channels.split(","))

    train_dir = REPO_ROOT / "local_data" / "raw_datasets" / "div2k" / "DIV2K_train_HR"
    val_dir = REPO_ROOT / "local_data" / "raw_datasets" / "div2k" / "DIV2K_valid_HR"
    hp3_dir = REPO_ROOT / "local_data" / "raw_datasets" / "jdd_gt_v1" / "hp3_superpixel" / "train"
    profile_path = REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json"

    train_pngs = sorted(train_dir.glob("*.png"))
    val_pngs = sorted(val_dir.glob("*.png"))
    hp3_npys = sorted(hp3_dir.glob("*.npy"))
    print(f"[INFO] device={device} ch={ch} D={args.max_delta} train_div2k={len(train_pngs)} val_div2k={len(val_pngs)} hp3_gt={len(hp3_npys)}")

    cm1 = load_hp3_color_matrix1()
    eld_synth = HP3ELDNoiseSynthesizer.from_json(profile_path)
    val_clips, grad_clips = build_fixed_val_suite(val_pngs, cm1, eld_synth, device, patch=args.patch_size)

    ds = VideoSeqDataset(
        train_pngs, hp3_npys, cm1,
        patch_size=args.patch_size,
        num_frames=args.num_frames,
        samples_per_epoch=args.samples_per_epoch,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )

    model = VideoDenoiseNetV1(
        in_ch=12, channels=ch, num_mid_blocks=args.mid_blocks,
        residual_mode=True, max_delta=args.max_delta,
    ).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        ck_init = torch.load(str(args.init_ckpt), map_location=device, weights_only=True)
        sd_init = ck_init["state_dict"] if (isinstance(ck_init, dict) and "state_dict" in ck_init) else ck_init
        model.load_state_dict(sd_init, strict=True)
        print(f"[INFO] Warm-started from {args.init_ckpt}")
    print(f"[INFO] VideoDenoiseNetV1 params={sum(p.numel() for p in model.parameters()):,} motion_weight={args.motion_weight}")

    fp32_ckpt = args.out_dir / "c24_res_fp32_best.pth"
    qat_ckpt = args.out_dir / "c24_res_qat_best.pth"

    summary: dict = {"config": vars(args).copy()}
    summary["config"]["out_dir"] = str(args.out_dir)
    summary["config"]["crops_dir"] = str(args.crops_dir)
    summary["config"]["init_ckpt"] = str(args.init_ckpt) if args.init_ckpt else None

    if not args.skip_fp32:
        fp32_metrics, fp32_hist = run_stage(
            "fp32", model, loader, eld_synth, val_clips, grad_clips, device,
            epochs=args.epochs_fp32, lr_start=args.lr_fp32, lr_end=1e-5,
            ckpt_best_path=fp32_ckpt, quantize_io_delta=False,
            max_delta=args.max_delta, motion_weight=args.motion_weight,
            save_crops_dir=args.crops_dir,
        )
        summary["fp32"] = fp32_metrics
        summary["fp32_history"] = fp32_hist
        print(f"[DONE FP32] val={fp32_metrics['val_pred_psnr']:.3f}dB (+{fp32_metrics['val_gain_db']:.3f}) | grad={fp32_metrics['grad_stats']}")

    if fp32_ckpt.exists():
        ck = torch.load(str(fp32_ckpt), map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"], strict=True)

    # Also evaluate PTQ (no QAT fine-tuning) with locked zp=128 I/O+delta quant
    ptq_metrics = evaluate_suite(
        model, val_clips, grad_clips, device,
        quantize_io_delta=True, max_delta=args.max_delta,
        tag="ptq_w8a8_zp128",
    )
    summary["ptq_io_delta_zp128"] = ptq_metrics
    print(f"[EVAL PTQ IO+DELTA zp=128] val={ptq_metrics['val_pred_psnr']:.3f}dB (+{ptq_metrics['val_gain_db']:.3f}) | grad={ptq_metrics['grad_stats']}")

    qat_mgr = ActivationQATManager(model, momentum=0.05)
    try:
        qat_metrics, qat_hist = run_stage(
            "qat", model, loader, eld_synth, val_clips, grad_clips, device,
            epochs=args.epochs_qat, lr_start=args.lr_qat, lr_end=1e-5,
            ckpt_best_path=qat_ckpt, quantize_io_delta=True,
            max_delta=args.max_delta, motion_weight=args.motion_weight,
            qat_mgr=qat_mgr, save_crops_dir=args.crops_dir,
        )
    finally:
        qat_mgr.remove()
    summary["qat"] = qat_metrics
    summary["qat_history"] = qat_hist
    print(f"[DONE QAT] val={qat_metrics['val_pred_psnr']:.3f}dB (+{qat_metrics['val_gain_db']:.3f}) | grad={qat_metrics['grad_stats']}")

    # Save 16 real HLG10 NHWC calibration tensors for QNN PTQ/compile
    calib_dir = REPO_ROOT / "local_data" / "qnn_calib" / "video_denoise_c24_res_nhwc"
    calib_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    idx_c = 0
    for clip in val_clips + grad_clips:
        for t in [0, 3]:
            if idx_c >= 16:
                break
            x_t = clip["noisy"][t : t + 1].to(device)
            p_prev_t = clip["noisy"][max(0, t - 1) : max(0, t - 1) + 1].to(device)
            curr_nhwc = np.ascontiguousarray(pack_unshuffle2(x_t).cpu().numpy().transpose(0, 2, 3, 1)).astype(np.float32)
            prev_nhwc = np.ascontiguousarray(pack_unshuffle2(p_prev_t).cpu().numpy().transpose(0, 2, 3, 1)).astype(np.float32)
            c_path = calib_dir / f"calib_curr_{idx_c:02d}.raw"
            p_path = calib_dir / f"calib_prev_{idx_c:02d}.raw"
            curr_nhwc.tofile(str(c_path))
            prev_nhwc.tofile(str(p_path))
            lines.append(f"input_curr:={str(c_path).replace(chr(92), '/')} input_prev:={str(p_path).replace(chr(92), '/')}")
            idx_c += 1
    (calib_dir / "calib_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    sum_path = args.out_dir / "c24_res_train_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved summary: {sum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
