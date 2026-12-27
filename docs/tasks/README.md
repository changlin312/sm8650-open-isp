# 待办任务清单（跨智能体交接包）

> **当前基线**：`main @ 03de8a4`（`v1.6.1-hardened`） · 活跃开发分支 `perf/s1-s2-pipeline-ultrahdr @ f93925e`（`v1.7.0-s1-s2`）  
> **硬件与安全红线**：开始任何任务前务必先阅读仓库根目录 [AGENTS.md](../../AGENTS.md)（禁止触碰 3 个稳定 HDR 模块、底层分区、用户相册、`AGC 9.6` / `mz21_cam_unlock`；RAW 域禁用暴力 INT8、坚持 Bayer 偶数对齐、多帧噪声折算、残差混合兜底、零生成式幻觉）。

## 任务总览

| 编号 | 任务文档 | 是否需要连接魅族 21 | 优先级 | 核心目标 |
| :---: | :--- | :---: | :---: | :--- |
| **T01** | [01-pmrid-v2-distill-and-blind-test.md](01-pmrid-v2-distill-and-blind-test.md) | **否（纯 PC 离线）** | **P0** | 利用 NPU 独占算力，通过 `v1` 教师蒸馏把 `PMRID-HP3-v2`（`4.68 GMACs`, `3.91 MiB`）推过 `59.2+ dB` 并完成 4 场景盲测与 QNN `W8A16` 验证 |
| **T02** | [02-uw-07x-noise-audit-and-front-calib.md](02-uw-07x-noise-audit-and-front-calib.md) | **否（先纯 PC 离线）** | **P1** | 利用 `local_data/raw_datasets/*cam3*` 复核并修复 `0.7× UW` 噪声表异常（`sigma_post_dn=0.0001`、ISO 100 `0.04 DN`），整理 `Front Cam 1` 标定方案 |
| **T03** | [03-r8-apk-shrink-and-gl-dedup.md](03-r8-apk-shrink-and-gl-dedup.md) | **否（纯 PC 编译）** | **P1** | 开启 R8 将 APK 从 `39.3 MB` 裁至 `~15–20 MB`；抽离 `RawHlgGlPipeline` 消除 74.7% GL 重复与 Color Science v4.0 漂移；统一 `CLOCK_BOOTTIME` A/V 同步 |
| **T04** | [04-device-verify-v170-s1-s2.md](04-device-verify-v170-s1-s2.md) | **是（复插手机后）** | **P0** | 真机验收 `v1.7.0-s1-s2`（S1 并行+融合、S2 原生 `libultrahdr` JPEG/EXIF/YUV420、Live Photo 曝光对齐、分块局部 `N_eff`），产出实测报告并合入 `main` |
| **T05** | [05-raw-video-iq-upgrade-and-gpu-lut.md](05-raw-video-iq-upgrade-and-gpu-lut.md) | 离线编码 + 真机验收 | **P2** | 在 GPU 帧时 `≤ 10–12 ms` 约束内升级 RAW 视频（Pass 0+1 融合 + RCD-lite + 线性域 TNR + 陀螺仪 EIS）并落地 M8 GPU `33³` 3D LUT `SpectraLab` |

## 通用环境速查（PC 端）

- **PyTorch CUDA 训练环境（RTX 3060 Laptop 6GB）**：
  - 解释器：`C:\Users\17996\anaconda3\envs\sm8650-research\python.exe`
  - **必设环境变量**：`$env:PYTHONNOUSERSITE="1"`（避免用户目录 CPU 版 torch 遮蔽 conda CUDA 2.6.0+cu124）
- **QAIRT 2.53.0 量化/编译环境**：
  - SDK：`C:\QualcomnSDK\qairt\2.53.0.261127`
  - 解释器：`C:\Users\17996\anaconda3\envs\sm8650-qairt\python.exe`
- **Android NDK / CMake / Gradle**：
  - 引擎编译：`powershell -ExecutionPolicy Bypass -File engine/build_android.ps1`
  - 第三方静态库（`libjpeg-turbo 3.1.0` + `libultrahdr v1.4.0`）：`powershell -ExecutionPolicy Bypass -File engine/build_third_party_android.ps1`
  - APK 编译：`powershell -ExecutionPolicy Bypass -File app/openisp/build_and_install.ps1`
- **魅族 21 设备序列号**：`461QYFDQ2247V`（若同时连着其他安卓设备，所有 `adb` 命令必须显式带 `-s 461QYFDQ2247V`，严禁操作其他设备）。
