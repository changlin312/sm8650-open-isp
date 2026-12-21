#!/usr/bin/env python3
"""RTX 3060 6GB AMP fine-tuning of PMRID using calibrated HP3 ELD physical noise.

Uses strictly non-generative, detail-preserving loss:
    Loss = L1(pred, gt) + grad_weight * MultiScaleGradientL1(pred, gt)
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eld.noise_synth import HP3ELDNoiseSynthesizer
from raw_io import load_dng_frame, pack_bayer_4ch


def multiscale_gradient_l1(pred: torch.Tensor, target: torch.Tensor, scales: int = 3) -> torch.Tensor:
    loss = pred.new_tensor(0.0)
    p, t = pred, target
    for s in range(scales):
        if s > 0:
            p = F.avg_pool2d(p, 2, 2)
            t = F.avg_pool2d(t, 2, 2)
        dp_x = p[..., :, 1:] - p[..., :, :-1]
        dt_x = t[..., :, 1:] - t[..., :, :-1]
        dp_y = p[..., 1:, :] - p[..., :-1, :]
        dt_y = t[..., 1:, :] - t[..., :-1, :]
        loss = loss + (dp_x - dt_x).abs().mean() + (dp_y - dt_y).abs().mean()
    return loss / float(scales)


class CleanBayerPatchDataset(Dataset):
    """Random RGGB-aligned 4-ch patches from clean HDR+-merged HP3 DNGs."""

    def __init__(self, dng_paths: list[Path], patch_4ch: int = 256, samples_per_epoch: int = 256):
        self.patch = patch_4ch
        self.samples_per_epoch = samples_per_epoch
        self.images: list[np.ndarray] = []
        for p in dng_paths:
            bayer, meta = load_dng_frame(p)
            # Flip vertically GBRG -> exact RGGB phase (zero border loss)
            if meta.cfa == "GBRG":
                bayer = np.ascontiguousarray(bayer[::-1, :])
            rggb = pack_bayer_4ch(bayer, "RGGB").transpose(2, 0, 1).astype(np.float32)  # (4, H2, W2)
            self.images.append(rggb)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.images[idx % len(self.images)]
        _, h, w = img.shape
        ps = self.patch
        y = random.randint(0, max(0, h - ps))
        x = random.randint(0, max(0, w - ps))
        crop = img[:, y : y + ps, x : x + ps].copy()
        # Preserve RGGB phase under pure 4-ch spatial flips
        if random.random() < 0.5:
            crop = crop[:, :, ::-1].copy()
        if random.random() < 0.5:
            crop = crop[:, ::-1, :].copy()
        return torch.from_numpy(crop)


def load_pmrid_network(pmrid_meg_dir: Path, device: torch.device) -> nn.Module:
    net_py = pmrid_meg_dir / "models" / "net_torch.py"
    ckpt = pmrid_meg_dir / "models" / "torch_pretrained.ckp"
    spec = importlib.util.spec_from_file_location("pmrid_net_torch", str(net_py))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.Network().to(device)
    state = torch.load(str(ckpt), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    net.load_state_dict(state, strict=True)
    return net


def default_synthetic_profile() -> dict:
    return {
        "scale_dn": 959.0,
        "k_linear_dn": {"slope": 6.0e-4, "intercept": 0.01},
        "sigma_read_log_k_dn": {"a": 0.72, "b": 0.55},
        "sigma_row_log_k_dn": {"a": 0.55, "b": -1.80},
        "tukey_lambda_median": 0.10,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=Path("manifests/hp3_eld_noise_profile_1.0x.json"))
    parser.add_argument("--gt-dir", type=Path, default=Path("local_data/raw_datasets/hp3_clean_gt"))
    parser.add_argument("--pmrid-repo", type=Path, default=Path("local_data/checkpoints/repos/PMRID-MegEngine"))
    parser.add_argument("--out-dir", type=Path, default=Path("local_data/checkpoints/pmrid_hp3_eld"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-4ch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--inp-scale", type=float, default=256.0)
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 AMP steps on synthetic CUDA patches")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    net = load_pmrid_network(args.pmrid_repo, device)
    synth = (
        HP3ELDNoiseSynthesizer.from_json(args.profile)
        if args.profile.exists()
        else HP3ELDNoiseSynthesizer(default_synthetic_profile())
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if args.smoke_test:
        net.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for step in range(2):
            clean = torch.rand((args.batch_size, 4, args.patch_4ch, args.patch_4ch), device=device) * 0.6 + 0.05
            iso = random.choice([400.0, 1600.0, 3200.0])
            n_eff = random.choice([1.0, 4.0, 6.5])
            noisy = synth.add_noise(clean, iso=iso, n_eff=n_eff)
            x_in = synth.ksigma_transform(noisy, iso=iso, n_eff=n_eff) * args.inp_scale
            t_gt = synth.ksigma_transform(clean, iso=iso, n_eff=n_eff) * args.inp_scale
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = net(x_in)
                loss_l1 = (pred - t_gt).abs().mean() / args.inp_scale
                loss_g = multiscale_gradient_l1(pred, t_gt) / args.inp_scale
                loss = loss_l1 + args.grad_weight * loss_g
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            print(f"[SMOKE step={step}] iso={iso:.0f} n_eff={n_eff:.1f} loss={loss.item():.6f} (l1={loss_l1.item():.6f}, grad={loss_g.item():.6f})")
        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"[SMOKE OK] Peak VRAM: {peak_mb:.1f} MiB")
        return 0

    dngs = sorted(args.gt_dir.glob("*.dng"))
    if not dngs:
        print(f"[ERROR] No clean GT .dng files found in {args.gt_dir}")
        return 1

    ds = CleanBayerPatchDataset(dngs, patch_4ch=args.patch_4ch, samples_per_epoch=256)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.perf_counter()
        running = 0.0
        for clean in dl:
            clean = clean.to(device, non_blocking=True)
            iso = random.uniform(400.0, 6400.0)
            # Mix single-frame and post-HDR+ multi-frame residual noise!
            n_eff = random.choice([1.0, 2.0, 4.0, 6.0, 6.5, 7.5])
            noisy = synth.add_noise(clean, iso=iso, n_eff=n_eff)
            x_in = synth.ksigma_transform(noisy, iso=iso, n_eff=n_eff) * args.inp_scale
            t_gt = synth.ksigma_transform(clean, iso=iso, n_eff=n_eff) * args.inp_scale

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = net(x_in)
                loss = (pred - t_gt).abs().mean() / args.inp_scale + args.grad_weight * (
                    multiscale_gradient_l1(pred, t_gt) / args.inp_scale
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
        sched.step()
        avg_loss = running / max(1, len(dl))
        dt = time.perf_counter() - t0
        print(f"[E{epoch:02d}/{args.epochs}] loss={avg_loss:.6f} lr={sched.get_last_lr()[0]:.2e} time={dt:.1f}s")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(net.state_dict(), str(args.out_dir / "pmrid_hp3_eld_best.pth"))
    print(f"[DONE] Best loss={best_loss:.6f} -> {args.out_dir / 'pmrid_hp3_eld_best.pth'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
