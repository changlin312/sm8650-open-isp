#!/usr/bin/env python3
"""Train PMRID-HP3-v2 (high-capacity HTP v75 RAW denoiser) on RTX 3060 6GB AMP.

Strictly non-generative fidelity loss:
    Loss = CharbonnierL1(pred, gt)
         + 0.30 * MultiScaleGradientL1(pred, gt, scales=3)
         + 0.15 * ChromaConsistencyL1(pred, gt)

Exports best checkpoint (.pth) and static FP32 ONNX ([1, 4, 256, 256] NCHW)
ready for QAIRT 2.53.0 W8A16 HTP v75 compilation.
"""

from __future__ import annotations

import argparse
import inspect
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
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from denoisers.pmrid_v2 import PMRIDv2Network
from eld.finetune_pmrid_hp3 import (
    CleanBayerPatchDataset,
    _list_gt_files,
    build_fixed_val_set,
    multiscale_gradient_l1,
)
from eld.noise_synth import HP3ELDNoiseSynthesizer


def charbonnier_l1(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


def chroma_consistency_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalize R-G and B-G color-cast blotches in RGGB 4-ch space (prevents shadow green/magenta drift)."""
    gp = 0.5 * (pred[:, 1:2] + pred[:, 2:3])
    gt = 0.5 * (target[:, 1:2] + target[:, 2:3])
    rg_err = ((pred[:, 0:1] - gp) - (target[:, 0:1] - gt)).abs().mean()
    bg_err = ((pred[:, 3:4] - gp) - (target[:, 3:4] - gt)).abs().mean()
    gg_err = ((pred[:, 1:2] - pred[:, 2:3]) - (target[:, 1:2] - target[:, 2:3])).abs().mean()
    return 0.45 * rg_err + 0.45 * bg_err + 0.10 * gg_err


def sample_iso_neff(batch_size: int) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for _ in range(batch_size):
        iso = float(2.0 ** random.uniform(math.log2(400.0), math.log2(8000.0)))
        if random.random() < 0.25:
            # 25% low N_eff (1.0..2.2) to excel on moving shadows with per-tile local N_eff!
            n_eff = random.uniform(1.0, 2.2)
        else:
            n_eff = random.uniform(2.2, 7.5)
        out.append((iso, n_eff))
    return out


@torch.no_grad()
def evaluate_val(
    net: nn.Module,
    val_items: list[tuple[torch.Tensor, torch.Tensor, float, float]],
    synth: HP3ELDNoiseSynthesizer,
    device: torch.device,
    inp_scale: float = 256.0,
) -> tuple[float, float, float]:
    net.eval()
    psnrs: list[float] = []
    l1s: list[float] = []
    grads: list[float] = []
    for clean, noisy, iso, n_eff in val_items:
        clean_d = clean.to(device)
        noisy_d = noisy.to(device)
        inp_k = synth.ksigma_transform(noisy_d, iso=iso, n_eff=n_eff, inverse=False) * inp_scale
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred_k = net(inp_k)
        pred_lin = synth.ksigma_transform(pred_k.float() / inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)
        mse = F.mse_loss(pred_lin, clean_d).item()
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        psnrs.append(psnr)
        l1s.append(F.l1_loss(pred_lin, clean_d).item())
        grads.append(multiscale_gradient_l1(pred_lin, clean_d).item())
    return float(np.mean(psnrs)), float(np.mean(l1s)), float(np.mean(grads))


def export_onnx(net: nn.Module, onnx_path: Path) -> None:
    net_cpu = net.cpu().float().eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)
    kw: dict[str, object] = {
        "export_params": True,
        "opset_version": 13,
        "do_constant_folding": True,
        "input_names": ["input_rggb"],
        "output_names": ["output_rggb"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(net_cpu, dummy, str(onnx_path), **kw)
    print(f"[OK] Exported static FP32 ONNX: {onnx_path} ({onnx_path.stat().st_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--gt-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "hp3_clean_gt_v1")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_v2")
    parser.add_argument("--model-name", type=str, default="pmrid_hp3_v2")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples-per-epoch", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth = HP3ELDNoiseSynthesizer.from_json(args.profile)
    train_paths = _list_gt_files(args.gt_dir / "train")
    val_paths = _list_gt_files(args.gt_dir / "val")
    if not train_paths or not val_paths:
        raise FileNotFoundError(f"Missing GT train/val files in {args.gt_dir}")

    train_ds = CleanBayerPatchDataset(train_paths, patch_4ch=256, samples_per_epoch=args.samples_per_epoch, augment=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_items = build_fixed_val_set(val_paths, synth, patch_4ch=256, n_crops=32, seed=args.seed)

    net = PMRIDv2Network().to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model: {args.model_name} | params={n_params:,} | device={device} | train={len(train_paths)} val={len(val_paths)}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    best_path = args.out_dir / f"{args.model_name}_best.pth"
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        net.train()
        ep_loss = 0.0
        n_steps = 0
        for clean_batch in train_loader:
            clean_batch = clean_batch.to(device, non_blocking=True)
            conds = sample_iso_neff(clean_batch.shape[0])
            noisy_list = []
            inp_k_list = []
            for b, (iso, n_eff) in enumerate(conds):
                c_b = clean_batch[b : b + 1]
                n_b = synth.add_noise(c_b, iso=iso, n_eff=n_eff)
                noisy_list.append(n_b)
                inp_k_list.append(synth.ksigma_transform(n_b, iso=iso, n_eff=n_eff, inverse=False) * 256.0)
            inp_k = torch.cat(inp_k_list, dim=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred_k = net(inp_k)
                pred_lin_list = []
                for b, (iso, n_eff) in enumerate(conds):
                    pl = synth.ksigma_transform(pred_k[b : b + 1].float() / 256.0, iso=iso, n_eff=n_eff, inverse=True)
                    pred_lin_list.append(pl)
                pred_lin = torch.cat(pred_lin_list, dim=0)
                loss = (
                    charbonnier_l1(pred_lin, clean_batch)
                    + 0.30 * multiscale_gradient_l1(pred_lin, clean_batch, scales=3)
                    + 0.15 * chroma_consistency_l1(pred_lin, clean_batch)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            val_psnr, val_l1, val_grad = evaluate_val(net, val_items, synth, device)
            marker = ""
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({"state_dict": net.state_dict(), "val_psnr": best_psnr, "epoch": epoch}, str(best_path))
                marker = " *BEST*"
            elapsed = time.perf_counter() - t0
            print(
                f"E{epoch:03d}/{args.epochs} | train_loss={ep_loss / max(1, n_steps):.6f} | "
                f"val_psnr={val_psnr:.3f} dB val_l1={val_l1:.6f} val_grad={val_grad:.6f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s{marker}",
                flush=True,
            )

    peak_mib = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    print(f"[DONE] Best val_psnr={best_psnr:.3f} dB (PMRID v1 baseline: 58.840 dB) | peak_vram={peak_mib:.1f} MiB")

    # Reload best weights and export static ONNX
    ckpt = torch.load(str(best_path), map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"], strict=True)
    onnx_path = args.out_dir / f"{args.model_name}_256.onnx"
    export_onnx(net, onnx_path)

    meta = {
        "model_name": args.model_name,
        "params": n_params,
        "best_val_psnr_db": best_psnr,
        "v1_baseline_val_psnr_db": 58.84,
        "epochs": args.epochs,
        "peak_vram_mib": round(peak_mib, 1),
    }
    (args.out_dir / f"{args.model_name}_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
