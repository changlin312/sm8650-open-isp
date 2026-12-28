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
import copy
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
    load_pmrid_network,
    multiscale_gradient_l1,
)
from eld.noise_synth import HP3ELDNoiseSynthesizer


class CleanBayerPatchDatasetD4(CleanBayerPatchDataset):
    """RGGB phase-safe D4 dihedral augmentation (flips + transpose with Gr/Gb swap)."""

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.images[idx % len(self.images)]
        _, h, w = img.shape
        ps = self.patch
        y = random.randint(0, max(0, h - ps))
        x = random.randint(0, max(0, w - ps))
        crop = img[:, y : y + ps, x : x + ps].copy()
        if self.augment:
            # Horizontal flip (preserves RGGB under 4-ch packed representation)
            if random.random() < 0.5:
                crop = crop[:, :, ::-1].copy()
            # Vertical flip
            if random.random() < 0.5:
                crop = crop[:, ::-1, :].copy()
            # Transpose with exact Gr/Gb channel swap (0=R, 1=Gr, 2=Gb, 3=B)
            if random.random() < 0.5:
                crop = crop[[0, 2, 1, 3]].transpose(0, 2, 1).copy()
            # Linear exposure gain jitter expands midtone/highlight dynamic range
            gain = random.uniform(0.6, 1.6)
            crop *= gain
            # Mild WB channel jitter prevents overfitting to warm indoor lighting
            crop[0] *= random.uniform(0.85, 1.15)  # R
            crop[3] *= random.uniform(0.85, 1.15)  # B
            crop = np.clip(crop, 0.0, 0.98)
        return torch.from_numpy(crop)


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
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[float, float, float, float]:
    net.eval()
    psnrs: list[float] = []
    l1s: list[float] = []
    grads: list[float] = []
    chromas: list[float] = []
    for clean, noisy, iso, n_eff in val_items:
        clean_d = clean.unsqueeze(0).to(device)
        noisy_d = noisy.unsqueeze(0).to(device)
        inp_k = synth.ksigma_transform(noisy_d, iso=iso, n_eff=n_eff, inverse=False) * inp_scale
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred_k = net(inp_k)
        pred_lin = synth.ksigma_transform(pred_k.float() / inp_scale, iso=iso, n_eff=n_eff, inverse=True).clamp(0.0, 1.0)
        mse = F.mse_loss(pred_lin, clean_d).item()
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        psnrs.append(psnr)
        l1s.append(F.l1_loss(pred_lin, clean_d).item())
        grads.append(multiscale_gradient_l1(pred_lin, clean_d).item())
        chromas.append(chroma_consistency_l1(pred_lin, clean_d).item())
    return float(np.mean(psnrs)), float(np.mean(l1s)), float(np.mean(grads)), float(np.mean(chromas))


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


def _compute_lr(epoch: int, total_epochs: int, max_lr: float, warmup_epochs: int = 5, min_lr: float = 1e-5) -> float:
    if epoch <= warmup_epochs:
        frac = float(epoch) / float(max(1, warmup_epochs))
        return max_lr * (0.1 + 0.9 * frac)
    t = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, t)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=REPO_ROOT / "manifests" / "hp3_eld_noise_profile_1.0x.json")
    parser.add_argument("--gt-dir", type=Path, default=REPO_ROOT / "local_data" / "raw_datasets" / "hp3_clean_gt_v1")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_v2")
    parser.add_argument("--model-name", type=str, default="pmrid_hp3_v2")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional warm-start PMRIDv2Network .pth")
    parser.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=REPO_ROOT / "local_data" / "checkpoints" / "pmrid_hp3_eld" / "pmrid_hp3_eld_v1_best.pth",
    )
    parser.add_argument(
        "--pmrid-repo",
        type=Path,
        default=REPO_ROOT / "local_data" / "checkpoints" / "repos" / "PMRID-MegEngine",
    )
    parser.add_argument("--kd-weight", type=float, default=0.35)
    parser.add_argument("--kd-frac", type=float, default=0.40)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--samples-per-epoch", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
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
    train_paths = _list_gt_files(args.gt_dir / "train")
    val_paths = _list_gt_files(args.gt_dir / "val")
    if not train_paths or not val_paths:
        raise FileNotFoundError(f"Missing GT train/val files in {args.gt_dir}")

    train_ds = CleanBayerPatchDatasetD4(train_paths, patch_4ch=256, samples_per_epoch=args.samples_per_epoch, augment=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_items = build_fixed_val_set(val_paths, synth, patch_4ch=256, n_crops=32, seed=args.seed)

    teacher = None
    teacher_baseline: dict[str, float] | None = None
    if args.kd_weight > 0.0 and args.teacher_ckpt is not None and args.teacher_ckpt.exists():
        teacher = load_pmrid_network(args.pmrid_repo, device, init_ckpt=args.teacher_ckpt)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        t_psnr, t_l1, t_grad, t_chroma = evaluate_val(teacher, val_items, synth, device, amp_dtype=amp_dtype)
        teacher_baseline = {
            "val_psnr_db": round(t_psnr, 4),
            "val_l1": round(t_l1, 7),
            "val_grad": round(t_grad, 7),
            "val_chroma": round(t_chroma, 7),
        }
        print(
            f"[TEACHER E00] {args.teacher_ckpt.name} | "
            f"val_psnr={t_psnr:.3f} dB val_l1={t_l1:.6f} val_grad={t_grad:.6f} val_chroma={t_chroma:.6f}",
            flush=True,
        )
    elif args.kd_weight > 0.0:
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_ckpt}")

    net = PMRIDv2Network().to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        init_obj = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=True)
        init_sd = init_obj["state_dict"] if (isinstance(init_obj, dict) and "state_dict" in init_obj) else init_obj
        net.load_state_dict(init_sd, strict=True)
        print(f"[INIT] Warm-started student from {args.init_ckpt}", flush=True)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    kd_epochs = max(1, int(round(args.epochs * args.kd_frac))) if (teacher is not None and args.kd_weight > 0.0) else 0
    print(
        f"Model: {args.model_name} | params={n_params:,} | device={device} | amp={amp_dtype} | "
        f"train={len(train_paths)} val={len(val_paths)} | "
        f"kd_weight={args.kd_weight} kd_epochs={kd_epochs}/{args.epochs} ema_decay={args.ema_decay}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    best_meta: dict[str, object] = {}
    best_path = args.out_dir / f"{args.model_name}_best.pth"
    history_records: list[dict[str, object]] = []
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        cur_lr = _compute_lr(epoch, args.epochs, args.lr, warmup_epochs=args.warmup_epochs, min_lr=1e-5)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if teacher is not None and epoch <= kd_epochs:
            w_kd = args.kd_weight * 0.5 * (1.0 + math.cos(math.pi * float(epoch - 1) / float(max(1, kd_epochs))))
        else:
            w_kd = 0.0

        net.train()
        ep_loss = 0.0
        ep_gt = 0.0
        ep_kd = 0.0
        n_steps = 0
        for clean_batch in train_loader:
            clean_batch = clean_batch.to(device, non_blocking=True)
            conds = sample_iso_neff(clean_batch.shape[0])
            inp_k_list = []
            for b, (iso, n_eff) in enumerate(conds):
                c_b = clean_batch[b : b + 1]
                n_b = synth.add_noise(c_b, iso=iso, n_eff=n_eff, jitter_corr=synth.use_spatial_corr)
                inp_k_list.append(synth.ksigma_transform(n_b, iso=iso, n_eff=n_eff, inverse=False) * 256.0)
            inp_k = torch.cat(inp_k_list, dim=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred_k = net(inp_k)
                t_k = None
                if w_kd > 0.0 and teacher is not None:
                    with torch.no_grad():
                        t_k = teacher(inp_k)

            # Compute K-Sigma inverse and fidelity losses in FP32 to prevent overflow/underflow
            pred_lin_list = []
            for b, (iso, n_eff) in enumerate(conds):
                pl = synth.ksigma_transform(pred_k[b : b + 1].float() / 256.0, iso=iso, n_eff=n_eff, inverse=True)
                pred_lin_list.append(pl)
            pred_lin = torch.cat(pred_lin_list, dim=0)

            loss_gt = (
                charbonnier_l1(pred_lin, clean_batch)
                + 0.30 * multiscale_gradient_l1(pred_lin, clean_batch, scales=3)
                + 0.15 * chroma_consistency_l1(pred_lin, clean_batch)
            )

            if t_k is not None:
                with torch.no_grad():
                    t_lin_list = []
                    for b, (iso, n_eff) in enumerate(conds):
                        tl = synth.ksigma_transform(t_k[b : b + 1].float() / 256.0, iso=iso, n_eff=n_eff, inverse=True)
                        t_lin_list.append(tl)
                    teacher_lin = torch.cat(t_lin_list, dim=0).clamp(0.0, 1.0)
                loss_kd = F.l1_loss(pred_lin, teacher_lin)
                loss = loss_gt + w_kd * loss_kd
            else:
                loss_kd = pred_lin.new_tensor(0.0)
                loss = loss_gt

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
            ep_gt += float(loss_gt.item())
            ep_kd += float(loss_kd.item())
            n_steps += 1

        do_val = (
            epoch == 1
            or epoch % args.val_every == 0
            or (epoch >= max(1, args.epochs - 30) and epoch % 5 == 0)
            or epoch == args.epochs
        )
        if do_val:
            raw_psnr, raw_l1, raw_grad, raw_chroma = evaluate_val(net, val_items, synth, device, amp_dtype=amp_dtype)
            ema_psnr, ema_l1, ema_grad, ema_chroma = evaluate_val(ema_net, val_items, synth, device, amp_dtype=amp_dtype)

            if ema_psnr >= raw_psnr:
                cand_src = "ema"
                cand_psnr, cand_l1, cand_grad, cand_chroma = ema_psnr, ema_l1, ema_grad, ema_chroma
                cand_state = ema_net.state_dict()
            else:
                cand_src = "raw"
                cand_psnr, cand_l1, cand_grad, cand_chroma = raw_psnr, raw_l1, raw_grad, raw_chroma
                cand_state = net.state_dict()

            marker = ""
            if cand_psnr > best_psnr:
                best_psnr = cand_psnr
                best_meta = {
                    "epoch": epoch,
                    "source": cand_src,
                    "val_psnr_db": round(cand_psnr, 4),
                    "val_l1": round(cand_l1, 7),
                    "val_grad": round(cand_grad, 7),
                    "val_chroma": round(cand_chroma, 7),
                }
                torch.save(
                    {
                        "state_dict": cand_state,
                        "source": cand_src,
                        "val_psnr": best_psnr,
                        "val_l1": cand_l1,
                        "val_grad": cand_grad,
                        "val_chroma": cand_chroma,
                        "epoch": epoch,
                    },
                    str(best_path),
                )
                marker = f" *BEST({cand_src})*"

            elapsed = time.perf_counter() - t0
            rec = {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, n_steps), 7),
                "train_gt_loss": round(ep_gt / max(1, n_steps), 7),
                "train_kd_loss": round(ep_kd / max(1, n_steps), 7),
                "w_kd": round(w_kd, 5),
                "lr": cur_lr,
                "raw_psnr_db": round(raw_psnr, 4),
                "raw_grad": round(raw_grad, 7),
                "ema_psnr_db": round(ema_psnr, 4),
                "ema_l1": round(ema_l1, 7),
                "ema_grad": round(ema_grad, 7),
                "ema_chroma": round(ema_chroma, 7),
                "elapsed_s": round(elapsed, 1),
            }
            history_records.append(rec)
            print(
                f"E{epoch:03d}/{args.epochs} | tr={rec['train_loss']:.6f} (gt={rec['train_gt_loss']:.6f} kd={rec['train_kd_loss']:.6f} w={w_kd:.3f}) | "
                f"raw={raw_psnr:.3f}dB(g={raw_grad:.6f}) ema={ema_psnr:.3f}dB(g={ema_grad:.6f} c={ema_chroma:.6f}) | "
                f"lr={cur_lr:.2e} | {elapsed:.1f}s{marker}",
                flush=True,
            )

    total_s = time.perf_counter() - t0
    peak_mib = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    t_str = f"{teacher_baseline['val_psnr_db']:.3f} dB" if teacher_baseline else "N/A"
    print(
        f"[DONE] Best val_psnr={best_psnr:.3f} dB ({best_meta.get('source')}@E{best_meta.get('epoch')}) | "
        f"Teacher v1 baseline={t_str} | time={total_s:.1f}s | peak_vram={peak_mib:.1f} MiB",
        flush=True,
    )

    # Reload best weights and export static ONNX
    ckpt = torch.load(str(best_path), map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"], strict=True)
    onnx_path = args.out_dir / f"{args.model_name}_256.onnx"
    export_onnx(net, onnx_path)

    meta = {
        "model_name": args.model_name,
        "params": n_params,
        "best_val_psnr_db": round(best_psnr, 4),
        "best_epoch": best_meta.get("epoch"),
        "best_source": best_meta.get("source"),
        "best_val_l1": best_meta.get("val_l1"),
        "best_val_grad": best_meta.get("val_grad"),
        "best_val_chroma": best_meta.get("val_chroma"),
        "teacher_baseline": teacher_baseline,
        "v1_baseline_val_psnr_db": 58.84,
        "v2_scratch_val_psnr_db": 58.5624,
        "epochs": args.epochs,
        "kd_weight": args.kd_weight,
        "kd_frac": args.kd_frac,
        "ema_decay": args.ema_decay,
        "total_time_s": round(total_s, 1),
        "peak_vram_mib": round(peak_mib, 1),
    }
    (args.out_dir / f"{args.model_name}_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    history = {
        "meta": meta,
        "records": history_records,
    }
    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
