#!/usr/bin/env python3
"""Train JDD-HP3-v1 (Joint Denoise + Demosaic, Bayer -> Linear RGB) on RTX 3060 6GB.

Strictly non-generative fidelity loss (computed in FP32):
  Loss = CharbonnierL1(pred, gt)
       + 0.30 * MultiScaleGradientL1(pred, gt, scales=3)
       + 0.25 * WBWeightedChromaL1(pred, gt)
       + 0.15 * WBWeightedChromaGradL1(pred, gt)

Hybrid True Linear RGB dataset:
  - 75% Unprocessed DIV2K HR PNGs -> HP3 Linear Camera RGB (with 0.5x anti-demosaic resize)
  - 25% Real HP3 2x2 superpixel demosaic-free Linear Camera RGB (hp3_clean_gt_v1)

At Epoch 0, evaluates the baseline (PMRID-HP3-v2 + RCD) on the exact same
32 fixed synthetic validation crops (20 DIV2K + 12 real HP3 superpixel).
"""

from __future__ import annotations

import argparse
import copy
import inspect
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

from denoisers.jdd_v1 import JDDNetV1
from denoisers.pmrid_v2 import PMRIDv2Network
from eld.finetune_pmrid_hp3 import multiscale_gradient_l1
from eld.noise_synth import HP3ELDNoiseSynthesizer
from jdd.rcd_ref import rcd_demosaic_rggb_torch, unpack_rggb_4ch_to_bayer_torch
from jdd.unprocess import (
    load_hp3_color_matrix1,
    mosaic_rggb_4ch_torch,
    unprocess_srgb_to_hp3_cam,
)


class HybridJDDDataset(Dataset):
    """75% Unprocessed DIV2K + 25% Real HP3 2x2 Superpixel True Linear RGB."""

    def __init__(
        self,
        div2k_pngs: list[Path],
        hp3_npys: list[Path],
        cm1: np.ndarray,
        patch_size: int = 512,
        samples_per_epoch: int = 512,
        hp3_ratio: float = 0.25,
        augment: bool = True,
    ):
        self.div2k_pngs = list(div2k_pngs)
        self.hp3_imgs = [np.load(p).astype(np.float32) for p in hp3_npys]  # (3, H, W)
        self.cm1 = cm1.astype(np.float32)
        self.patch = int(patch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.hp3_ratio = float(hp3_ratio)
        self.augment = bool(augment)
        self._div2k_cache: dict[Path, np.ndarray] = {}
        # Preload small set if <= 100 images (2K RGB u8 ~ 12 MB each; keep cache <= 48 imgs for RAM safety)
        self._max_cache = 48

    def _load_div2k(self, path: Path) -> np.ndarray:
        img = self._div2k_cache.get(path)
        if img is None:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read {path}")
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(self._div2k_cache) >= self._max_cache:
                self._div2k_cache.pop(next(iter(self._div2k_cache)))
            self._div2k_cache[path] = img
        return img

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        use_hp3 = bool(self.hp3_imgs) and (
            not self.div2k_pngs or random.random() < self.hp3_ratio
        )
        ps = self.patch
        if use_hp3:
            img = random.choice(self.hp3_imgs)
            _, h, w = img.shape
            y = random.randint(0, max(0, h - ps))
            x = random.randint(0, max(0, w - ps))
            crop = img[:, y : y + ps, x : x + ps].copy()
            if self.augment:
                if random.random() < 0.5:
                    crop = crop[:, :, ::-1].copy()
                if random.random() < 0.5:
                    crop = crop[:, ::-1, :].copy()
                if random.random() < 0.5:
                    crop = crop.transpose(0, 2, 1).copy()
                crop *= random.uniform(0.6, 1.6)
                crop[0] *= random.uniform(0.85, 1.15)
                crop[2] *= random.uniform(0.85, 1.15)
                crop = np.clip(crop, 0.0, 0.98)
            wb = np.array([2.01, 1.0, 1.66], dtype=np.float32)
            return torch.from_numpy(crop), torch.from_numpy(wb)

        path = random.choice(self.div2k_pngs)
        img_u8 = self._load_div2k(path)
        h, w, _ = img_u8.shape
        # 50% chance to 0.5x downsample (suppresses residual camera demosaic in DIV2K PNGs)
        if min(h, w) >= ps * 2 and random.random() < 0.5:
            img_u8 = cv2.resize(img_u8, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            h, w, _ = img_u8.shape
        if h < ps or w < ps:
            scale = max(ps / h, ps / w)
            img_u8 = cv2.resize(img_u8, (int(math.ceil(w * scale)), int(math.ceil(h * scale))), interpolation=cv2.INTER_AREA)
            h, w, _ = img_u8.shape
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)
        crop_u8 = img_u8[y : y + ps, x : x + ps].copy()
        if self.augment:
            if random.random() < 0.5:
                crop_u8 = crop_u8[:, ::-1, :].copy()
            if random.random() < 0.5:
                crop_u8 = crop_u8[::-1, :, :].copy()
            if random.random() < 0.5:
                crop_u8 = crop_u8.transpose(1, 0, 2).copy()
        cam_chw, wb_gains = unprocess_srgb_to_hp3_cam(crop_u8, cm1=self.cm1)
        wb = np.array(wb_gains, dtype=np.float32)
        return torch.from_numpy(cam_chw), torch.from_numpy(wb)


def charbonnier_l1(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


def flat_shadow_smooth_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """GT-supervised flat-shadow smoothness loss (strictly non-generative).

    Strongly weights spatial gradient error in low-gradient, low-luminance regions
    to suppress residual noise grain in shadows without blurring real edges.
    """
    gx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]

    with torch.no_grad():
        g_mag_x = gx_t.abs().mean(dim=1, keepdim=True)
        g_mag_y = gy_t.abs().mean(dim=1, keepdim=True)
        luma_x = 0.5 * (target[:, :, :, 1:].mean(dim=1, keepdim=True) + target[:, :, :, :-1].mean(dim=1, keepdim=True))
        luma_y = 0.5 * (target[:, :, 1:, :].mean(dim=1, keepdim=True) + target[:, :, :-1, :].mean(dim=1, keepdim=True))
        w_x = torch.exp(-g_mag_x / 0.008) * torch.exp(-luma_x / 0.08)
        w_y = torch.exp(-g_mag_y / 0.008) * torch.exp(-luma_y / 0.08)

    lx = ((gx_p - gx_t).abs() * w_x).mean() / (w_x.mean() + 1e-4)
    ly = ((gy_p - gy_t).abs() * w_y).mean() / (w_y.mean() + 1e-4)
    return 0.5 * (lx + ly)


def wb_weighted_chroma_losses(
    pred: torch.Tensor,
    target: torch.Tensor,
    wb_gains: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WB-weighted (R-G, B-G) L1 and gradient L1 in Linear Camera RGB space."""
    w = wb_gains.view(-1, 3, 1, 1)
    p = pred * w
    t = target * w
    p_rg = p[:, 0:1] - p[:, 1:2]
    p_bg = p[:, 2:3] - p[:, 1:2]
    t_rg = t[:, 0:1] - t[:, 1:2]
    t_bg = t[:, 2:3] - t[:, 1:2]
    l_chroma = 0.5 * ((p_rg - t_rg).abs().mean() + (p_bg - t_bg).abs().mean())

    def _grad_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dx = ((a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])).abs().mean()
        dy = ((a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])).abs().mean()
        return 0.5 * (dx + dy)

    l_cgrad = 0.5 * (_grad_l1(p_rg, t_rg) + _grad_l1(p_bg, t_bg))
    return l_chroma, l_cgrad


def sample_iso_neff(batch_size: int) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for _ in range(batch_size):
        iso = float(2.0 ** random.uniform(math.log2(200.0), math.log2(8000.0)))
        if random.random() < 0.25:
            n_eff = random.uniform(1.0, 2.2)
        else:
            n_eff = random.uniform(2.2, 7.5)
        out.append((iso, n_eff))
    return out


def build_fixed_val_set(
    div2k_val_pngs: list[Path],
    hp3_val_npys: list[Path],
    cm1: np.ndarray,
    synth: HP3ELDNoiseSynthesizer,
    patch_size: int = 512,
    n_div2k: int = 20,
    n_hp3: int = 12,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, str]]:
    """Build fixed synthetic validation set: (clean_rgb_3hw, noisy_rggb_4hw, wb_3, iso, n_eff, src)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    iso_grid = [400.0, 800.0, 1600.0, 3200.0, 6400.0]
    neff_grid = [1.0, 2.0, 4.0, 6.5]
    items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, str]] = []

    if div2k_val_pngs:
        chosen = [div2k_val_pngs[i % len(div2k_val_pngs)] for i in range(n_div2k)]
        for i, p in enumerate(chosen):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb_u8.shape
            if min(h, w) >= patch_size * 2:
                rgb_u8 = cv2.resize(rgb_u8, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                h, w, _ = rgb_u8.shape
            y = rng.randint(0, max(0, h - patch_size))
            x = rng.randint(0, max(0, w - patch_size))
            crop_u8 = rgb_u8[y : y + patch_size, x : x + patch_size]
            r_g = rng.uniform(1.75, 2.25)
            b_g = rng.uniform(1.45, 1.85)
            exp_g = rng.uniform(0.35, 0.90)
            cam_chw, wb_gains = unprocess_srgb_to_hp3_cam(
                crop_u8, cm1=cm1, fixed_params=(r_g, b_g, exp_g)
            )
            iso = iso_grid[i % len(iso_grid)]
            n_eff = neff_grid[(i // len(iso_grid) + i) % len(neff_grid)]
            clean_rgb = torch.from_numpy(cam_chw)
            clean_rggb = mosaic_rggb_4ch_torch(clean_rgb.unsqueeze(0))
            noisy_rggb = synth.add_noise(clean_rggb, iso=iso, n_eff=n_eff)[0]
            items.append((clean_rgb, noisy_rggb, torch.tensor(wb_gains, dtype=torch.float32), iso, n_eff, "div2k"))

    if hp3_val_npys:
        hp3_imgs = [np.load(p).astype(np.float32) for p in hp3_val_npys]
        for i in range(n_hp3):
            img = hp3_imgs[i % len(hp3_imgs)]
            _, h, w = img.shape
            y = int(np_rng.integers(0, max(1, h - patch_size + 1)))
            x = int(np_rng.integers(0, max(1, w - patch_size + 1)))
            crop = np.clip(img[:, y : y + patch_size, x : x + patch_size].copy(), 0.0, 0.98)
            iso = iso_grid[i % len(iso_grid)]
            n_eff = neff_grid[(i + 1) % len(neff_grid)]
            clean_rgb = torch.from_numpy(crop)
            clean_rggb = mosaic_rggb_4ch_torch(clean_rgb.unsqueeze(0))
            noisy_rggb = synth.add_noise(clean_rggb, iso=iso, n_eff=n_eff)[0]
            items.append((clean_rgb, noisy_rggb, torch.tensor([2.01, 1.0, 1.66], dtype=torch.float32), iso, n_eff, "hp3"))

    return items


@torch.no_grad()
def evaluate_val(
    net: nn.Module,
    val_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, str]],
    synth: HP3ELDNoiseSynthesizer,
    device: torch.device,
    mode: str = "jdd",  # "jdd" or "pmrid_rcd"
    inp_scale: float = 256.0,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    net.eval()
    psnrs: list[float] = []
    psnrs_div2k: list[float] = []
    psnrs_hp3: list[float] = []
    chromas: list[float] = []
    cgrads: list[float] = []
    grads: list[float] = []

    for clean_rgb, noisy_rggb, wb, iso, n_eff, src in val_items:
        clean_d = clean_rgb.unsqueeze(0).to(device)
        noisy_d = noisy_rggb.unsqueeze(0).to(device)
        wb_d = wb.unsqueeze(0).to(device)
        inp_k = synth.ksigma_transform(noisy_d, iso=iso, n_eff=n_eff, inverse=False) * inp_scale
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred_k = net(inp_k)
        pred_lin = synth.ksigma_transform(pred_k.float() / inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)
        if mode == "pmrid_rcd":
            bayer = unpack_rggb_4ch_to_bayer_torch(pred_lin)
            pred_rgb = rcd_demosaic_rggb_torch(bayer, wb_gains=wb_d)
        else:
            pred_rgb = pred_lin

        mse = F.mse_loss(pred_rgb, clean_d).item()
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        psnrs.append(psnr)
        if src == "div2k":
            psnrs_div2k.append(psnr)
        else:
            psnrs_hp3.append(psnr)
        lc, lcg = wb_weighted_chroma_losses(pred_rgb, clean_d, wb_d)
        chromas.append(float(lc.item()))
        cgrads.append(float(lcg.item()))
        grads.append(float(multiscale_gradient_l1(pred_rgb, clean_d).item()))

    return {
        "psnr_db": round(float(np.mean(psnrs)), 4),
        "psnr_div2k_db": round(float(np.mean(psnrs_div2k)), 4) if psnrs_div2k else 0.0,
        "psnr_hp3_db": round(float(np.mean(psnrs_hp3)), 4) if psnrs_hp3 else 0.0,
        "grad_l1": round(float(np.mean(grads)), 7),
        "chroma_l1": round(float(np.mean(chromas)), 7),
        "chroma_grad_l1": round(float(np.mean(cgrads)), 7),
    }


def export_onnx(net: nn.Module, onnx_path: Path) -> None:
    net_cpu = net.cpu().float().eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)
    kw: dict[str, object] = {
        "export_params": True,
        "opset_version": 13,
        "do_constant_folding": True,
        "input_names": ["input_rggb"],
        "output_names": ["output_rgb"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(net_cpu, dummy, str(onnx_path), **kw)
    print(f"[OK] Exported static FP32 ONNX: {onnx_path} ({onnx_path.stat().st_size:,} bytes)", flush=True)


def _compute_lr(epoch: int, total_epochs: int, max_lr: float, warmup_epochs: int = 5, min_lr: float = 1e-5) -> float:
    if epoch <= warmup_epochs:
        return max_lr * (0.1 + 0.9 * (float(epoch) / float(max(1, warmup_epochs))))
    t = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, t)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--jdd-gt-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "jdd_gt_v1")
    parser.add_argument("--div2k-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "div2k")
    parser.add_argument("--init-v2-ckpt", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_v2" / "pmrid_hp3_v2_best.pth")
    parser.add_argument("--init-jdd-ckpt", type=Path, default=None, help="Optional full 192/192 warm-start JDDNetV1 checkpoint")
    parser.add_argument("--grad-weight", type=float, default=0.30)
    parser.add_argument("--flat-smooth-weight", type=float, default=0.0)
    parser.add_argument("--save-last", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "jdd_hp3_v1")
    parser.add_argument("--model-name", type=str, default="jdd_hp3_v1")
    parser.add_argument("--head-ch", type=int, default=48)
    parser.add_argument("--num-head-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--samples-per-epoch", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    synth = HP3ELDNoiseSynthesizer.from_json(args.profile)
    cm1 = load_hp3_color_matrix1()

    hp3_train = sorted((args.jdd_gt_dir / "hp3_superpixel" / "train").glob("*.npy"))
    hp3_val = sorted((args.jdd_gt_dir / "hp3_superpixel" / "val").glob("*.npy"))

    div2k_train_dir = args.div2k_dir / "DIV2K_train_HR"
    div2k_valid_dir = args.div2k_dir / "DIV2K_valid_HR"
    if div2k_train_dir.exists() and len(list(div2k_train_dir.glob("*.png"))) >= 100:
        div2k_train_pngs = sorted(div2k_train_dir.glob("*.png"))
        # Always keep DIV2K_valid_HR[80:] (20 images) so the 32-crop val set is bit-exact vs JDD-v1
        if div2k_valid_dir.exists() and len(list(div2k_valid_dir.glob("*.png"))) >= 100:
            div2k_val_pngs = sorted(div2k_valid_dir.glob("*.png"))[80:]
        elif div2k_valid_dir.exists():
            div2k_val_pngs = sorted(div2k_valid_dir.glob("*.png"))[:20]
        else:
            div2k_val_pngs = div2k_train_pngs[-20:]
    elif div2k_valid_dir.exists() and len(list(div2k_valid_dir.glob("*.png"))) >= 20:
        all_v = sorted(div2k_valid_dir.glob("*.png"))
        div2k_train_pngs = all_v[:80]
        div2k_val_pngs = all_v[80:]
    else:
        div2k_train_pngs = []
        div2k_val_pngs = []

    print(
        f"[DATA] DIV2K train={len(div2k_train_pngs)} val={len(div2k_val_pngs)} | "
        f"HP3 superpixel train={len(hp3_train)} val={len(hp3_val)}",
        flush=True,
    )

    train_ds = HybridJDDDataset(
        div2k_pngs=div2k_train_pngs,
        hp3_npys=hp3_train,
        cm1=cm1,
        patch_size=512,
        samples_per_epoch=args.samples_per_epoch,
        hp3_ratio=0.25,
        augment=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_items = build_fixed_val_set(
        div2k_val_pngs=div2k_val_pngs,
        hp3_val_npys=hp3_val,
        cm1=cm1,
        synth=synth,
        patch_size=512,
        n_div2k=20 if div2k_val_pngs else 0,
        n_hp3=12 if div2k_val_pngs else 32,
        seed=args.seed,
    )

    # Evaluate Epoch-0 baseline: PMRID-HP3-v2 + RCD on the EXACT SAME 32 val crops
    baseline_metrics: dict[str, float] | None = None
    if args.init_v2_ckpt.exists():
        v2_base = PMRIDv2Network().to(device).eval()
        obj = torch.load(str(args.init_v2_ckpt), map_location="cpu", weights_only=True)
        sd = obj["state_dict"] if (isinstance(obj, dict) and "state_dict" in obj) else obj
        v2_base.load_state_dict(sd, strict=True)
        baseline_metrics = evaluate_val(v2_base, val_items, synth, device, mode="pmrid_rcd", amp_dtype=amp_dtype)
        print(
            f"[BASELINE E00] PMRID-HP3-v2 + RCD | "
            f"psnr={baseline_metrics['psnr_db']:.3f} dB "
            f"(div2k={baseline_metrics['psnr_div2k_db']:.3f}, hp3={baseline_metrics['psnr_hp3_db']:.3f}) | "
            f"grad={baseline_metrics['grad_l1']:.6f} chroma={baseline_metrics['chroma_l1']:.6f} "
            f"cgrad={baseline_metrics['chroma_grad_l1']:.6f}",
            flush=True,
        )
        del v2_base
        torch.cuda.empty_cache() if device.type == "cuda" else None

    net = JDDNetV1(head_ch=args.head_ch, num_head_blocks=args.num_head_blocks).to(device)
    if args.init_jdd_ckpt is not None and args.init_jdd_ckpt.exists():
        j_obj = torch.load(str(args.init_jdd_ckpt), map_location="cpu", weights_only=True)
        j_sd = j_obj["state_dict"] if (isinstance(j_obj, dict) and "state_dict" in j_obj) else j_obj
        net.load_state_dict(j_sd, strict=True)
        print(f"[INIT] Full warm-start ({len(j_sd)} tensors) from {args.init_jdd_ckpt.name}", flush=True)
    elif args.init_v2_ckpt.exists():
        n_loaded, n_own = net.load_pmrid_v2_backbone(args.init_v2_ckpt)
        print(f"[INIT] Warm-started {n_loaded}/{n_own} tensors from {args.init_v2_ckpt.name}", flush=True)

    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[MODEL] {args.model_name} | head_ch={args.head_ch} head_blocks={args.num_head_blocks} | "
        f"params={n_params:,} | device={device} | amp={amp_dtype} | epochs={args.epochs}",
        flush=True,
    )

    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    best_meta: dict[str, object] = {}
    best_path = args.out_dir / f"{args.model_name}_best.pth"
    last_path = args.out_dir / f"{args.model_name}_last.pth"
    history_records: list[dict[str, object]] = []
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        cur_lr = _compute_lr(epoch, args.epochs, args.lr, warmup_epochs=args.warmup_epochs, min_lr=1e-5)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        net.train()
        ep_loss = 0.0
        n_steps = 0
        for clean_rgb, wb_gains in train_loader:
            clean_rgb = clean_rgb.to(device, non_blocking=True)
            wb_gains = wb_gains.to(device, non_blocking=True)
            clean_rggb = mosaic_rggb_4ch_torch(clean_rgb)
            conds = sample_iso_neff(clean_rgb.shape[0])
            inp_k_list = []
            for b, (iso, n_eff) in enumerate(conds):
                n_b = synth.add_noise(clean_rggb[b : b + 1], iso=iso, n_eff=n_eff, jitter_corr=synth.use_spatial_corr)
                inp_k_list.append(synth.ksigma_transform(n_b, iso=iso, n_eff=n_eff, inverse=False) * 256.0)
            inp_k = torch.cat(inp_k_list, dim=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred_k = net(inp_k)

            # K-Sigma inverse & strictly non-generative fidelity loss in FP32
            pred_lin_list = []
            for b, (iso, n_eff) in enumerate(conds):
                pl = synth.ksigma_transform(pred_k[b : b + 1].float() / 256.0, iso=iso, n_eff=n_eff, inverse=True)
                pred_lin_list.append(pl)
            pred_lin = torch.cat(pred_lin_list, dim=0)

            l_charb = charbonnier_l1(pred_lin, clean_rgb)
            l_grad = multiscale_gradient_l1(pred_lin, clean_rgb, scales=3)
            l_chroma, l_cgrad = wb_weighted_chroma_losses(pred_lin, clean_rgb, wb_gains)
            l_flat = flat_shadow_smooth_l1(pred_lin, clean_rgb) if args.flat_smooth_weight > 0.0 else pred_lin.new_tensor(0.0)
            loss = l_charb + args.grad_weight * l_grad + 0.25 * l_chroma + 0.15 * l_cgrad + args.flat_smooth_weight * l_flat

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {global_step}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            d_ema = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for p_ema, p_raw in zip(ema_net.parameters(), net.parameters()):
                    p_ema.mul_(d_ema).add_(p_raw.detach(), alpha=1.0 - d_ema)
                for b_ema, b_raw in zip(ema_net.buffers(), net.buffers()):
                    b_ema.copy_(b_raw)

            ep_loss += float(loss.item())
            n_steps += 1

        do_val = (
            epoch == 1
            or epoch % args.val_every == 0
            or (epoch >= max(1, args.epochs - 20) and epoch % 5 == 0)
            or epoch == args.epochs
        )
        if do_val:
            raw_m = evaluate_val(net, val_items, synth, device, mode="jdd", amp_dtype=amp_dtype)
            ema_m = evaluate_val(ema_net, val_items, synth, device, mode="jdd", amp_dtype=amp_dtype)
            if ema_m["psnr_db"] >= raw_m["psnr_db"]:
                cand_src, cand_m, cand_sd = "ema", ema_m, ema_net.state_dict()
            else:
                cand_src, cand_m, cand_sd = "raw", raw_m, net.state_dict()

            marker = ""
            if cand_m["psnr_db"] > best_psnr:
                best_psnr = cand_m["psnr_db"]
                best_meta = {"epoch": epoch, "source": cand_src, **cand_m}
                torch.save(
                    {
                        "state_dict": cand_sd,
                        "head_ch": args.head_ch,
                        "num_head_blocks": args.num_head_blocks,
                        "source": cand_src,
                        "epoch": epoch,
                        **cand_m,
                    },
                    str(best_path),
                )
                marker = f" *BEST({cand_src})*"

            if args.save_last:
                torch.save(
                    {
                        "state_dict": ema_net.state_dict(),
                        "raw_state_dict": net.state_dict(),
                        "head_ch": args.head_ch,
                        "num_head_blocks": args.num_head_blocks,
                        "epoch": epoch,
                        "ema": ema_m,
                        "raw": raw_m,
                    },
                    str(last_path),
                )

            elapsed = time.perf_counter() - t0
            rec = {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, n_steps), 7),
                "lr": cur_lr,
                "raw": raw_m,
                "ema": ema_m,
                "elapsed_s": round(elapsed, 1),
            }
            history_records.append(rec)
            print(
                f"E{epoch:03d}/{args.epochs} | tr={rec['train_loss']:.6f} | "
                f"raw={raw_m['psnr_db']:.3f}dB ema={ema_m['psnr_db']:.3f}dB "
                f"(d2k={ema_m['psnr_div2k_db']:.3f} hp3={ema_m['psnr_hp3_db']:.3f} "
                f"g={ema_m['grad_l1']:.5f} c={ema_m['chroma_l1']:.5f}) | "
                f"lr={cur_lr:.2e} | {elapsed:.1f}s{marker}",
                flush=True,
            )

    total_s = time.perf_counter() - t0
    peak_mib = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    print(
        f"[DONE] Best val_psnr={best_psnr:.3f} dB ({best_meta.get('source')}@E{best_meta.get('epoch')}) | "
        f"Baseline PMRID-v2+RCD={baseline_metrics['psnr_db'] if baseline_metrics else 'N/A'} dB | "
        f"time={total_s:.1f}s | peak_vram={peak_mib:.1f} MiB",
        flush=True,
    )

    ckpt = torch.load(str(best_path), map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"], strict=True)
    onnx_path = args.out_dir / f"{args.model_name}_256.onnx"
    export_onnx(net, onnx_path)

    summary = {
        "model_name": args.model_name,
        "head_ch": args.head_ch,
        "num_head_blocks": args.num_head_blocks,
        "params": n_params,
        "best_meta": best_meta,
        "baseline_pmrid_v2_rcd": baseline_metrics,
        "div2k_train_count": len(div2k_train_pngs),
        "div2k_val_count": len(div2k_val_pngs),
        "hp3_train_count": len(hp3_train),
        "hp3_val_count": len(hp3_val),
        "epochs": args.epochs,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "grad_weight": args.grad_weight,
        "flat_smooth_weight": args.flat_smooth_weight,
        "total_time_s": round(total_s, 1),
        "peak_vram_mib": round(peak_mib, 1),
    }
    (args.out_dir / f"{args.model_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "train_history.json").write_text(json.dumps({"meta": summary, "records": history_records}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
