#!/usr/bin/env python3
"""RTX 3060 6GB AMP fine-tuning of PMRID using calibrated HP3 ELD physical noise.

Uses strictly non-generative, detail-preserving loss:
    Loss = L1(pred, gt) + grad_weight * MultiScaleGradientL1(pred, gt)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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


def _load_rggb_4ch(path: Path) -> np.ndarray:
    """Load canonical RGGB (4, H2, W2) float32 linear [0, 1] image from .npy or .dng."""
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path)).astype(np.float32)
        if arr.ndim != 3 or arr.shape[0] != 4:
            raise ValueError(f"Expected (4, H2, W2) array in {path}, got {arr.shape}")
        return np.ascontiguousarray(np.clip(arr, 0.0, 1.0))
    bayer, meta = load_dng_frame(path)
    # Flip vertically GBRG -> exact RGGB phase (zero border loss)
    if meta.cfa == "GBRG":
        bayer = np.ascontiguousarray(bayer[::-1, :])
    elif meta.cfa == "BGGR":
        bayer = np.ascontiguousarray(bayer[::-1, ::-1])
    elif meta.cfa == "GRBG":
        bayer = np.ascontiguousarray(bayer[:, ::-1])
    return np.ascontiguousarray(pack_bayer_4ch(bayer, "RGGB").transpose(2, 0, 1).astype(np.float32))


def _list_gt_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    npys = sorted(directory.glob("*.npy"))
    if npys:
        return npys
    return sorted(directory.glob("*.dng"))


class CleanBayerPatchDataset(Dataset):
    """Random RGGB-aligned 4-ch patches from clean HDR+-merged HP3 GT images."""

    def __init__(
        self,
        paths: list[Path],
        patch_4ch: int = 256,
        samples_per_epoch: int = 256,
        augment: bool = True,
    ):
        self.patch = patch_4ch
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment
        self.images: list[np.ndarray] = [_load_rggb_4ch(p) for p in paths]
        if not self.images:
            raise ValueError("Empty GT image list")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.images[idx % len(self.images)]
        _, h, w = img.shape
        ps = self.patch
        y = random.randint(0, max(0, h - ps))
        x = random.randint(0, max(0, w - ps))
        crop = img[:, y : y + ps, x : x + ps].copy()
        if self.augment:
            # Preserve RGGB phase under pure 4-ch spatial flips
            if random.random() < 0.5:
                crop = crop[:, :, ::-1].copy()
            if random.random() < 0.5:
                crop = crop[:, ::-1, :].copy()
            # Linear exposure gain jitter expands midtone/highlight dynamic range
            gain = random.uniform(0.6, 1.6)
            crop *= gain
            # Mild WB channel jitter prevents overfitting to warm indoor lighting
            crop[0] *= random.uniform(0.85, 1.15)  # R
            crop[3] *= random.uniform(0.85, 1.15)  # B
            crop = np.clip(crop, 0.0, 0.98)
        return torch.from_numpy(crop)


VAL_CONDITIONS: list[tuple[float, float]] = [
    (1600.0, 6.5),
    (3200.0, 6.5),
    (3200.0, 1.0),
    (6400.0, 6.5),
]


def build_fixed_val_set(
    val_paths: list[Path],
    synth: HP3ELDNoiseSynthesizer,
    patch_4ch: int = 256,
    n_crops: int = 32,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor, float, float]]:
    """Pre-generate deterministic (clean, noisy, iso, n_eff) validation crops."""
    imgs = [_load_rggb_4ch(p) for p in val_paths]
    rng = random.Random(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    val_items: list[tuple[torch.Tensor, torch.Tensor, float, float]] = []

    for i in range(n_crops):
        img = imgs[i % len(imgs)]
        _, h, w = img.shape
        y = rng.randint(0, max(0, h - patch_4ch))
        x = rng.randint(0, max(0, w - patch_4ch))
        clean = torch.from_numpy(img[:, y : y + patch_4ch, x : x + patch_4ch].copy()).unsqueeze(0)
        iso, n_eff = VAL_CONDITIONS[i % len(VAL_CONDITIONS)]
        # Reproducible CPU noise realization for exact epoch-to-epoch comparability
        cpu_state = torch.get_rng_state()
        torch.manual_seed(seed * 1000 + i)
        noisy = synth.add_noise(clean, iso=iso, n_eff=n_eff)
        torch.set_rng_state(cpu_state)
        val_items.append((clean[0], noisy[0], iso, n_eff))
    _ = gen
    return val_items


@torch.no_grad()
def evaluate_val(
    net: nn.Module,
    val_items: list[tuple[torch.Tensor, torch.Tensor, float, float]],
    synth: HP3ELDNoiseSynthesizer,
    inp_scale: float,
    grad_weight: float,
    device: torch.device,
) -> dict[str, float]:
    net.eval()
    l1_sum = 0.0
    grad_sum = 0.0
    loss_sum = 0.0
    psnr_sum = 0.0
    n = len(val_items)

    for clean_cpu, noisy_cpu, iso, n_eff in val_items:
        clean = clean_cpu.unsqueeze(0).to(device)
        noisy = noisy_cpu.unsqueeze(0).to(device)
        x_in = synth.ksigma_transform(noisy, iso=iso, n_eff=n_eff, inverse=False) * inp_scale
        t_gt = synth.ksigma_transform(clean, iso=iso, n_eff=n_eff, inverse=False) * inp_scale
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = net(x_in)
            l1 = (pred - t_gt).abs().mean() / inp_scale
            lg = multiscale_gradient_l1(pred, t_gt) / inp_scale
            loss = l1 + grad_weight * lg
        pred_lin = synth.ksigma_transform(pred.float() / inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)
        mse = F.mse_loss(pred_lin, clean).item()
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))

        l1_sum += float(l1.item())
        grad_sum += float(lg.item())
        loss_sum += float(loss.item())
        psnr_sum += psnr

    return {
        "val_loss": loss_sum / max(1, n),
        "val_l1": l1_sum / max(1, n),
        "val_grad_l1": grad_sum / max(1, n),
        "val_psnr_db": psnr_sum / max(1, n),
    }


def sample_iso_neff() -> tuple[float, float]:
    """Log-uniform ISO in [400, 8000] and N_eff ensuring synthetic ISO_eff >= 180."""
    choices_neff = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.5]
    log_lo = math.log(400.0)
    log_hi = math.log(8000.0)
    for _ in range(50):
        iso = math.exp(random.uniform(log_lo, log_hi))
        n_eff = random.choice(choices_neff)
        if (iso / n_eff) >= 180.0:
            return iso, n_eff
    return 3200.0, 6.5


def load_pmrid_network(pmrid_meg_dir: Path, device: torch.device, init_ckpt: Path | None = None) -> nn.Module:
    net_py = pmrid_meg_dir / "models" / "net_torch.py"
    ckpt = init_ckpt if init_ckpt is not None else (pmrid_meg_dir / "models" / "torch_pretrained.ckp")
    spec = importlib.util.spec_from_file_location("pmrid_net_torch", str(net_py))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.Network().to(device)
    state = torch.load(str(ckpt), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    torch_state = {}
    for k, v in state.items():
        if isinstance(v, np.ndarray):
            torch_state[k] = torch.from_numpy(v.copy())
        elif torch.is_tensor(v):
            torch_state[k] = v
        else:
            torch_state[k] = torch.tensor(v)
    net.load_state_dict(torch_state, strict=True)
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
    parser.add_argument("--gt-dir", type=Path, default=Path("local_data/raw_datasets/hp3_clean_gt_v1"))
    parser.add_argument("--pmrid-repo", type=Path, default=Path("local_data/checkpoints/repos/PMRID-MegEngine"))
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional warm-start .pth/.ckp weights")
    parser.add_argument("--model-name", type=str, default="pmrid_hp3_eld_v1", help="Output checkpoint stem")
    parser.add_argument("--out-dir", type=Path, default=Path("local_data/checkpoints/pmrid_hp3_eld"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--samples-per-epoch", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-4ch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-weight", type=float, default=0.25)
    parser.add_argument("--inp-scale", type=float, default=256.0)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 AMP steps on synthetic CUDA patches")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    net = load_pmrid_network(args.pmrid_repo, device, init_ckpt=args.init_ckpt)
    synth = (
        HP3ELDNoiseSynthesizer.from_json(args.profile)
        if args.profile.exists()
        else HP3ELDNoiseSynthesizer(default_synthetic_profile())
    )
    print(
        f"[INFO] Profile: {args.profile} | spatial_corr={synth.use_spatial_corr} "
        f"ch_k_scale={[round(x, 3) for x in synth.ch_k_scale]} "
        f"ch_rho_x={[round(x, 3) for x in synth.ch_rho_x]}"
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

    train_paths = _list_gt_files(args.gt_dir / "train")
    val_paths = _list_gt_files(args.gt_dir / "val")
    if not train_paths:
        # Backward-compatible flat directory fallback
        train_paths = _list_gt_files(args.gt_dir)
    if not train_paths:
        print(f"[ERROR] No clean GT .npy/.dng files found in {args.gt_dir}")
        return 1
    if not val_paths:
        val_paths = train_paths[-1:]
        print(f"[WARN] No val/ dir found; using last train file for validation: {val_paths[0].name}")

    print(f"[INFO] Loaded train GT count={len(train_paths)}, val GT count={len(val_paths)}")
    print(f"[INFO] Hyperparams: epochs={args.epochs}, samples/ep={args.samples_per_epoch}, bs={args.batch_size}, lr={args.lr}, grad_w={args.grad_weight}")

    ds = CleanBayerPatchDataset(
        train_paths,
        patch_4ch=args.patch_4ch,
        samples_per_epoch=args.samples_per_epoch,
        augment=True,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-6)
    val_items = build_fixed_val_set(val_paths, synth, patch_4ch=args.patch_4ch, n_crops=32, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.out_dir / f"{args.model_name}_best.pth"
    last_path = args.out_dir / f"{args.model_name}_last.pth"
    hist_path = args.out_dir / "train_history.json"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    # Epoch 0 baseline evaluation (pretrained PMRID weights + HP3 KSigma)
    val0 = evaluate_val(net, val_items, synth, args.inp_scale, args.grad_weight, device)
    print(
        f"[E00/{args.epochs}] BASELINE  val_loss={val0['val_loss']:.6f}  "
        f"val_l1={val0['val_l1']:.6f}  val_grad={val0['val_grad_l1']:.6f}  val_psnr={val0['val_psnr_db']:.2f} dB"
    )

    history: dict[str, object] = {
        "epochs": args.epochs,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": args.batch_size,
        "patch_4ch": args.patch_4ch,
        "lr": args.lr,
        "grad_weight": args.grad_weight,
        "train_files": [p.name for p in train_paths],
        "val_files": [p.name for p in val_paths],
        "epoch0_baseline": val0,
        "records": [],
    }
    best_val_loss = float("inf")
    best_record: dict[str, float | int] = {"epoch": 0, **val0}

    for epoch in range(1, args.epochs + 1):
        net.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        running_l1 = 0.0
        running_g = 0.0

        for clean in dl:
            clean = clean.to(device, non_blocking=True)
            iso, n_eff = sample_iso_neff()
            noisy = synth.add_noise(clean, iso=iso, n_eff=n_eff, jitter_corr=synth.use_spatial_corr)
            x_in = synth.ksigma_transform(noisy, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale
            t_gt = synth.ksigma_transform(clean, iso=iso, n_eff=n_eff, inverse=False) * args.inp_scale

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = net(x_in)
                loss_l1 = (pred - t_gt).abs().mean() / args.inp_scale
                loss_g = multiscale_gradient_l1(pred, t_gt) / args.inp_scale
                loss = loss_l1 + args.grad_weight * loss_g
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            running_loss += float(loss.item())
            running_l1 += float(loss_l1.item())
            running_g += float(loss_g.item())

        sched.step()
        nb = max(1, len(dl))
        avg_loss = running_loss / nb
        avg_l1 = running_l1 / nb
        avg_g = running_g / nb
        lr_cur = float(sched.get_last_lr()[0])
        dt = time.perf_counter() - t0

        rec: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_l1": avg_l1,
            "train_grad_l1": avg_g,
            "lr": lr_cur,
            "time_s": dt,
        }

        if (epoch % args.val_every == 0) or (epoch == args.epochs):
            val_m = evaluate_val(net, val_items, synth, args.inp_scale, args.grad_weight, device)
            rec.update(val_m)
            mark = ""
            if val_m["val_loss"] < best_val_loss:
                best_val_loss = val_m["val_loss"]
                best_record = {"epoch": epoch, **val_m}
                torch.save(net.state_dict(), str(best_path))
                mark = "  *BEST*"
            print(
                f"[E{epoch:02d}/{args.epochs}] tr_loss={avg_loss:.6f} lr={lr_cur:.2e} {dt:.1f}s | "
                f"val_loss={val_m['val_loss']:.6f} val_grad={val_m['val_grad_l1']:.6f} "
                f"val_psnr={val_m['val_psnr_db']:.2f} dB{mark}"
            )
        else:
            print(f"[E{epoch:02d}/{args.epochs}] tr_loss={avg_loss:.6f} (l1={avg_l1:.6f}, grad={avg_g:.6f}) lr={lr_cur:.2e} {dt:.1f}s")

        history["records"].append(rec)

    torch.save(net.state_dict(), str(last_path))
    total_s = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
    history["best"] = best_record
    history["total_time_s"] = round(total_s, 2)
    history["peak_vram_mb"] = round(peak_mb, 1)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(
        f"\n[DONE] Total={total_s:.1f}s | Peak VRAM={peak_mb:.1f} MiB | "
        f"Baseline val_psnr={val0['val_psnr_db']:.2f} dB (loss={val0['val_loss']:.6f}) -> "
        f"Best E{best_record['epoch']:02d} val_psnr={best_record['val_psnr_db']:.2f} dB (loss={best_record['val_loss']:.6f})"
    )
    print(f"[OK] Saved best: {best_path}")
    print(f"[OK] Saved last: {last_path}")
    print(f"[OK] Saved history: {hist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
