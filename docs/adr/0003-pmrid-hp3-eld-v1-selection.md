# ADR 0003：选定 `PMRID_HP3_ELD v1` 作为 Phase 2 HTP v75 `W8A16` 部署降噪模型

- **状态**：Accepted
- **日期**：2026-12-21
- **关联报告**：[`reports/phase1_eld_v1_blind_test.md`](../../reports/phase1_eld_v1_blind_test.md)
- **前置决策**：[`ADR 0002`](0002-phase1-blind-test-and-eld-calibration.md)

## 背景

根据 ADR 0002，我们完成了三星 HP3（魅族 21 主摄 `Cam 0`）`1.0x` 真实物理 ELD 噪声标定（[`manifests/hp3_eld_noise_profile_1.0x.json`](../../manifests/hp3_eld_noise_profile_1.0x.json)，剔除纹理白墙首组 PTC 后系统增益 `R² = 0.999992`，并确认实测散粒噪声增益比出厂 DNG `NoiseProfile` 高约 30%），并使用 7 组 `HDR+` 融合 `gt100` 干净底片（6 训练 + 1 验证，剔除 3 组翻拍屏幕）在本机 RTX 3060 Laptop 6GB 上以纯保真损失 `L1 + 0.25 * MultiScaleGradientL1` 完成 `PMRID` 轻量微调（60 epochs，`152.5 s`，峰值显存 `518.9 MiB`）。

## 决策

1. **接受 `PMRID_HP3_ELD v1`（搭配 `HP3ELDNoiseSynthesizer.ksigma_transform` 与 `manifests/hp3_eld_noise_profile_1.0x.json`）作为 `v0.2.0` 归档基线与 Phase 2 HTP v75 `W8A16` 端侧部署降噪模型**，与纯物理 `HDR+ Phys` 及可选 `DemosaicNet` 组成多挡位管线。
2. **量化部署约束**：严守 `AGENTS.md` 红线，只允许 `W8A16`（INT8 per-channel 权重 + 16-bit 激活 + 32-bit 偏置）导出至 Hexagon `HTP v75`，严禁 RAW 激活全 INT8。
3. **版本演进规划**：当前 `v1` 训练集聚焦偏暗室内中低亮度（`MeanDN 45–61`），后续如补充白天户外 `ISO 100` 自然场景，可在同一套标定与验证流程上迭代 `v2` 权重。

## 定量依据

- **验证集（固定 32 个 `256×256` 4-ch crop，`ISO 1600–6400`, `N_eff 1.0–6.5`）**：
  - `E00` 基线（官方权重 + HP3 `KSigma`）：`val_loss = 0.004562`，`val_grad = 0.005340`，`val_psnr = 56.87 dB`
  - `E55` 最优：`val_loss = 0.003601`（**-21.1%**），`val_grad = 0.004249`（**-20.4%**），**`val_psnr = 58.84 dB`（`+1.97 dB`）**
- **4 组实拍盲测（`night` / `isz21` / `indoor` / `backlit`）200% 局部目视与客观指标**：
  - 暗部降噪增益（相对 `HDR+ Phys`）：**`+1.42 dB ~ +3.50 dB`**（自适应 `α`：**`+1.01 dB ~ +2.92 dB`**）
  - 细节纹理保留率（`detail` ROI Sobel 梯度均值 / `HDR+ Phys`）：**`0.956 ~ 0.991`**（自适应 `α`：**`0.961 ~ 0.992`**），显著优于旧通用权重 `PMRID` 的 `0.849 ~ 0.935`
  - 零偏色、零切块接缝、零生成式脑补，用户目视验收通过。
