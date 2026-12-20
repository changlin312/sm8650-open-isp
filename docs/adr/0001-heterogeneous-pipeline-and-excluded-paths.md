# ADR 0001：采用 GPU + NPU 异构开源管线及已排除路线

- **状态**：Accepted
- **日期**：2026-12-21
- **来源**：[00-handover-baseline.md](../00-handover-baseline.md)

## 背景

目标设备为魅族 21（`M2461`，骁龙 8 Gen 3 / `SM8650`），当前系统为「一加 15 ColorOS 17 `/system` + 魅族 21 原厂 `/vendor`」混搭 ROM，主力日常拍照由 `AGC 9.6` 承担。我们需要一条软硬件异构打通、100% 真实无脑补、参数完全可控的独立计算摄影管线。

## 决策

采用三段式异构管线，并复用成熟开源算法与高通原生 QAIRT (QNN) 工具链：

1. **Stage 1（Adreno 750 GPU / Vulkan or OpenCL）**：纯物理多帧对齐与重建（HDR+ 频域维纳融合 / Sabre 手持多帧核回归），输出高信噪比 16-bit Bayer RAW。
2. **Stage 2（Hexagon HTP v75 NPU / QNN `W8A16` or `FP16`）**：严格保真型（非生成式）AI RAW 降噪（首选路线 A：PMRID）或联合去噪解拜耳（备选路线 B：DemosaicNet / RawNIND-JDDC），配合偶数对齐 Overlap-Tile 与残差混合 `α`。
3. **Stage 3（CPU / GPU）**：前中期不做复杂调色，仅封装 16-bit DNG + 极简预览 JPG，以便与 AGC 9.6 同参数客观对照。

## 已明确排除的路线

1. **将闭源 `AGC 9.6 / libgcastartup.so` 直接移植到 8 Gen 3 NPU**：
   - `libgcastartup.so`（143.5 MB）是高度混淆的 ARM64 静态二进制；GCam 9.x 已转向 Google Tensor（TPU/GXP），在骁龙上仅走 CPU/OpenCL 回退路径；改动布局会破坏 `.agc` 的十六进制补丁。
2. **从一加 15 官方 ROM 提取 `OplusCamera` 适配到魅族 21**：
   - 依赖私有 `com.oplus.*` Vendor Tags 与 Oplus APS/CamX 魔改 HAL；一加 15 为 `SM8850` + IMX906/JN5，离线 HTP 二进制与传感器标定与 `SM8650` + HP3 完全不兼容。
3. **引入 GAN / Diffusion / 生成式超分模型**：
   - 会凭空编造不存在的纹理和伪细节，违背真实保真的审美原则。

## 后果

- 工程精力集中在可复现的跨平台链路打通（Phase 0 硬件摸底 → Phase 1 PC 离线盲测 → Phase 2 C++ CLI → Phase 3 App 壳子）。
- 不破坏现有 AGC 9.6 与 `mz21_cam_unlock`，可随时进行客观画质对照与及时止损。
