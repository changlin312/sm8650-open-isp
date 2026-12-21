# Phase 1 定制 `PMRID_HP3_ELD v1` 盲测报告

基于三星 HP3 `1.0x` 实测 ELD 物理噪声模型（[`manifests/hp3_eld_noise_profile_1.0x.json`](../manifests/hp3_eld_noise_profile_1.0x.json)）与 7 组 `HDR+` 融合 `gt100` 干净底片（6 训练 + 1 验证，剔除 3 组翻拍屏幕），在本机 RTX 3060 Laptop 6GB 上完成 AMP 轻量微调后，与基线在 4 组真实盲测场景上的横向对比。

## 1. 训练摘要（RTX 3060 Laptop 6GB AMP）

- 训练集 / 验证集：`6` 组训练 / `1` 组验证（剔除 3 组翻拍屏幕）
- 超参数：`epochs=60`, `samples/ep=256`, `batch_size=8`, `patch=256×256 (4ch)`, `lr=0.0001`, `grad_weight=0.25`
- 耗时 / 峰值显存：**152.54 s** / **518.9 MiB**
- Epoch 0 基线（官方权重 + HP3 KSigma）：`val_loss = 0.004562`, `val_grad = 0.005340`, `val_psnr = 56.87 dB`
- 最优 Epoch `55`：`val_loss = 0.003601`, `val_grad = 0.004249`, `val_psnr = 58.84 dB`（**`+1.97 dB`**）

## 2. 4 场景客观指标（暗部降噪增益 + 细节纹理保留率）

- **暗部降噪增益**（相对 `HDR+ Phys`，越正表示暗部残差越干净）
- **细节保留率**（`detail` ROI Sobel 梯度均值 / `HDR+ Phys`，`1.000` 表示与 `HDR+ Phys` 纹理锐度一致，明显低于 `1.0` 代表涂抹平滑）

| 场景 | ISO | `N_eff` | `HDR+` vs 单帧 | 旧 PMRID 降噪(vs HDR+) | `ELD v1` 全量降噪(vs HDR+) | `ELD v1` 自适应降噪 | 细节保留: `DNet` | 细节保留: 旧 PMRID | 细节保留: `ELD v1` 全量 | 细节保留: `ELD v1` 自适应 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | 1497 | 6.51 | +3.16 dB | +11.11 dB | +2.01 dB | +1.69 dB | 1.009 | 0.897 | **0.976** | **0.981** |
| `isz21` | 1881 | 6.26 | +3.42 dB | +4.66 dB | +1.42 dB | +1.01 dB | 1.018 | 0.935 | **0.991** | **0.992** |
| `indoor` | 1563 | 6.47 | +2.68 dB | +10.13 dB | +2.52 dB | +2.07 dB | 1.011 | 0.910 | **0.980** | **0.985** |
| `backlit` | 1519 | 6.56 | +3.11 dB | +14.31 dB | +3.50 dB | +2.92 dB | 1.007 | 0.849 | **0.956** | **0.961** |

## 3. 200% 局部对比拼图

- `night`：Night 1.0x (ISO 1497, 1/33s)
  - Detail: [`night_detail_200pct.jpg`](phase1_eld_v1_crops/night_detail_200pct.jpg)
  - Shadow: [`night_shadow_200pct.jpg`](phase1_eld_v1_crops/night_shadow_200pct.jpg)
- `isz21`：ISZ 2.1x (ISO 1881, 1/25s)
  - Detail: [`isz21_detail_200pct.jpg`](phase1_eld_v1_crops/isz21_detail_200pct.jpg)
  - Shadow: [`isz21_shadow_200pct.jpg`](phase1_eld_v1_crops/isz21_shadow_200pct.jpg)
- `indoor`：Indoor 1.0x (ISO 1563, 1/33s)
  - Detail: [`indoor_detail_200pct.jpg`](phase1_eld_v1_crops/indoor_detail_200pct.jpg)
  - Shadow: [`indoor_shadow_200pct.jpg`](phase1_eld_v1_crops/indoor_shadow_200pct.jpg)
- `backlit`：Backlit 1.0x EV-1 (ISO 1519, 1/67s)
  - Detail: [`backlit_detail_200pct.jpg`](phase1_eld_v1_crops/backlit_detail_200pct.jpg)
  - Shadow: [`backlit_shadow_200pct.jpg`](phase1_eld_v1_crops/backlit_shadow_200pct.jpg)
