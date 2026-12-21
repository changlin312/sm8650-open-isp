# Phase 1 PC 端离线盲测报告（魅族 21 实拍 4 场景）

- **日期**：2026-12-21
- **分支**：`exp/phase1-offline-blind-test`
- **配置**：[`research/configs/phase1_default.yaml`](../research/configs/phase1_default.yaml)
- **数据集清单**：[`manifests/phase1_dataset_inventory.yml`](../manifests/phase1_dataset_inventory.yml)（4 组 × 8 帧 = 32 帧未加工 16-bit `GBRG` DNG + 2 组 AGC 9.6 对照）
- **运行设备**：本机 CPU PyTorch `2.12.1+cpu`（`PMRID` 仅 ~4 MB，`DemosaicNet` 仅 ~2 MB，全尺寸 12MP 离线可复现）
- **状态**：**已完成目视拍板（见 [ADR 0002](../docs/adr/0002-phase1-blind-test-and-eld-calibration.md)）：保留 `HDR+ Phys` 与 `HDR+ DemosaicNet` 为自然细节基线，舍弃通用 `PMRID` 权重，转向 HP3 ELD 物理噪声标定 + RTX 3060 轻量微调**

> 注：`rawpy 0.28.0` 枚举不含 `RCD`，中性参考显影自动回退为 **`DCB`**（同白平衡、无自动提亮、16-bit 线性转 sRGB）。图中 Panel 1 标签写为 `RCD` 为显示文案笔误，实际算法为 `DCB`。

---

## 1. 量化结果汇总（4 组实拍场景）

| 场景 | ISO / 快门 | 经验有效帧数 `N_eff` | HDR+ 耗时 (s) | PMRID 耗时 (s) | DemosaicNet 耗时 (s) | 单帧暗部噪声 `σ` | HDR+ 纯物理降噪 | PMRID `α=1.0` 降噪 | PMRID 亮度自适应 `α` 降噪 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`night`（1.0×）** | `1497 / 1/33s` | **`6.51 / 8`** | `26.60` | **`3.21`** (`ISOe=230`) | `20.17` | `0.01037` | `+3.17 dB` | **`+14.27 dB`** | **`+12.00 dB`** |
| **`isz21`（2.1× 真 ISZ）** | `1881 / 1/25s` | **`6.26 / 8`** | `25.00` | **`2.84`** (`ISOe=300`) | `20.12` | `0.01037` | `+3.43 dB` | `+8.08 dB` | `+6.85 dB` |
| **`indoor`（1.0×）** | `1563 / 1/33s` | **`6.47 / 8`** | `24.45` | **`2.94`** (`ISOe=242`) | `19.91` | `0.00968` | `+2.67 dB` | `+12.81 dB` | `+10.78 dB` |
| **`backlit`（1.0× EV-1）** | `1519 / 1/67s` | **`6.56 / 8`** | `22.92` | **`2.79`** (`ISOe=231`) | `20.25` | `0.00622` | `+3.11 dB` | **`+17.42 dB`** | **`+13.96 dB`** |

> **关键惊喜**：`PMRID` 在 PC CPU 上跑完一整张 **12MP（`4000×3000`）** 仅需 **`2.79–3.21 秒`**（权重仅 **4.18 MB**），远小于 Phase 0 压测过的 `NAFNet-DeNoise`（117 MB / 63.5 GMACs），在魅族 21 **SM8650 HTP v75 NPU** 上预计可做到 **数百毫秒级**！

---

## 2. 200% 局部像素级盲测拼图

（所有拼图均为 `256×256` 原图区域 → `512×512` 最近邻放大；`AGC 9.6 JPG` 为紧接着手持补拍，构图略有偏移仅作画质/锐度风格参考。）

### 2.1 `night`（1.0×，ISO 1497，1/33s）
- 细节区：[`night_detail_200pct.jpg`](phase1_crops/night_detail_200pct.jpg)
- 暗部区：[`night_shadow_200pct.jpg`](phase1_crops/night_shadow_200pct.jpg)
- 总览：[`night_overview.jpg`](phase1_crops/night_overview.jpg)

### 2.2 `isz21`（2.1× 原生 ISZ，ISO 1881，1/25s）
- 细节区：[`isz21_detail_200pct.jpg`](phase1_crops/isz21_detail_200pct.jpg)
- 暗部区：[`isz21_shadow_200pct.jpg`](phase1_crops/isz21_shadow_200pct.jpg)
- 总览：[`isz21_overview.jpg`](phase1_crops/isz21_overview.jpg)

### 2.3 `indoor`（1.0×，ISO 1563，1/33s）
- 细节区：[`indoor_detail_200pct.jpg`](phase1_crops/indoor_detail_200pct.jpg)
- 暗部区：[`indoor_shadow_200pct.jpg`](phase1_crops/indoor_shadow_200pct.jpg)
- 总览：[`indoor_overview.jpg`](phase1_crops/indoor_overview.jpg)

### 2.4 `backlit`（1.0× EV-1，ISO 1519，1/67s）
- 细节区：[`backlit_detail_200pct.jpg`](phase1_crops/backlit_detail_200pct.jpg)
- 暗部区：[`backlit_shadow_200pct.jpg`](phase1_crops/backlit_shadow_200pct.jpg)
- 总览：[`backlit_overview.jpg`](phase1_crops/backlit_overview.jpg)

---

## 3. 正式目视验收结论（2026-12-21 已拍板）

1. **色彩相位与拼接质量**：**零偏绿/偏品、零分块接缝**——`GBRG` → `RGGB`（`PMRID` 垂直翻转）和 `GBRG` → `GRBG`（`DemosaicNet` 180° 翻转）与 HP3 实拍 DNG 完全对齐。
2. **`HDR+ Phys` 与 `HDR+ DemosaicNet` 胜出（自然真实细节）**：
   - `2. HDR+ Phys` 纯物理压噪 **`+2.7 ~ +3.4 dB`**（`N_eff ≈ 6.3–6.6 / 8`），完全保留真实微粒与锐利边缘；
   - `5. HDR+ DemosaicNet` 边缘利落、伪色少且无涂抹，与 `HDR+ Phys` 色彩接近。
3. **通用预训练 `PMRID` 判定为过度涂抹（舍弃现成权重）**：
   - 用户目视确认两个 `PMRID` 模式（`α=1.0` 与 `adapt α`）均抹去了过多细微细节；根本原因系 MegEngine 官方 `KSigma` 标定与魅族 21 三星 HP3 噪声分布及融合后残差噪声失配。
4. **最终决策（[ADR 0002](../docs/adr/0002-phase1-blind-test-and-eld-calibration.md)）**：
   - 保留 `HDR+ Phys` 与 `HDR+ DemosaicNet` 作为自然细节基线；
   - 转向 **HP3 专属 ELD 物理噪声标定**（`DARK SWEEP` + `PTC SWEEP`），使用本机 **RTX 3060 Laptop 6GB** 基于保真型 `L1 + MultiScaleGradientL1` 损失轻量微调 `PMRID`，完成后重跑同套 4 场景 200% 盲测再决定是否部署 NPU 降噪。

---

## 4. 下一步（HP3 ELD 标定与 RTX 3060 轻量微调）

1. 安装隔离 CUDA PyTorch（`sm8650-research` + NJU `cu124` 镜像）；
2. 升级 `SM8650 RawBurst v0.2.0` 增加一键 `DARK SWEEP` 与 `PTC SWEEP`；
3. 采集暗场 + 平场标定序列及 8–12 组日光 `ISO 100` 干净底片；
4. 拟合 HP3 ELD 参数 → RTX 3060 微调 `PMRID_HP3_ELD` → 同套 4 场景 200% 复测拍板。
