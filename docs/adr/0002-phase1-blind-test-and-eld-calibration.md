# ADR 0002：Phase 1 盲测结论——保留物理与 DemosaicNet 基线，转向 HP3 ELD 物理噪声标定与轻量微调

- **状态**：Accepted
- **日期**：2026-12-21
- **关联报告**：[`reports/phase1_offline_blind_test.md`](../../reports/phase1_offline_blind_test.md)

## 背景

在 4 组魅族 21 实拍多帧 RAW（`night` / `isz21` / `indoor` / `backlit`，共计 32 帧未加工 `GBRG` DNG）上完成横向盲测后，目视 200% 局部拼图得出明确结论：

1. **`HDR+ Phys`（纯物理 8 帧频域维纳融合）** 与 **`HDR+ DemosaicNet`（联合去马赛克）** 均保留了自然真实的光学微纹理与边缘锐度，色彩准确，观感最佳。
2. **通用预训练 `PMRID`**（无论 `α=1.0` 还是亮度自适应 `α`）均存在过度降噪、抹去细微真实纹理的问题。根本原因是 MegEngine 官方权重在 Megvii 相机噪声曲线（`K_coeff` / `B_coeff`）上训练，与三星 HP3 物理噪声分布及 HDR+ 融合后残差噪声特性不匹配。

## 决策

1. **舍弃“直接使用通用预训练 PMRID 权重”方案**；保留 **`HDR+ Phys`** 与 **`HDR+ DemosaicNet`** 作为客观自然细节对照基线。
2. **新增 HP3 ELD（Extreme Low-light Denoising）物理噪声标定与轻量微调路线**：
   - 升级 `SM8650 RawBurst` 至 `v0.2.0`，增加一键 `DARK SWEEP`（暗场噪声/条纹/黑电平 FPN 标定）与 `PTC SWEEP`（光子转移曲线系统增益 `K(ISO)` 标定）。
   - 在本机 **RTX 3060 Laptop 6GB**（隔离 Conda `sm8650-research` + `cu124` PyTorch）上，基于真实标定的 HP3 ELD 物理噪声合成单帧及融合后 `N_eff` 残差噪声，使用纯保真型 **`L1 + MultiScaleGradientL1`** 损失微调 `PMRID`。
3. 微调完成后，重新跑同一套 4 组场景 200% 盲测；只有**在保留不输 `HDR+ Phys` 微纹理的前提下明显降低暗部彩噪**，定制 `PMRID_HP3_ELD` 才会被选为 Phase 2 HTP v75 部署模型，否则直接以纯物理 `HDR+ Phys`（+ 可选 DemosaicNet）进入端侧工程。

## 后果

- 需要补充约 2 分钟的魅族 21 实机暗场 + 平场标定连拍，以及 8–12 组日光/高照度 `ISO 100` 干净底片用于微调训练。
- 彻底消除开源权重跨域失配导致的过度涂抹问题，同时严守零 GAN/生成式脑补红线。
