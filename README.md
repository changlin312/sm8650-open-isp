# sm8650-open-isp

面向 **魅族 21（`M2461` / 骁龙 8 Gen 3 / `SM8650`）** 的开源异构计算摄影管线与独立相机 App（`com.sm8650.openisp`）：**Adreno 750 GPU** 负责纯物理多帧对齐、亚像素傅里叶维纳融合与 `1.5× (27MP)` 多帧超分细节重建，**Hexagon HTP v75 NPU** 负责严格保真型（非生成式）RAW 降噪，**Stage 3 C++ 显影引擎** 输出 **Display P3 + ISO 21496-1 Ultra HDR JPEG**（默认 `2.3 EV` headroom）与可选 **16-bit 线性 DNG**。

> 必读：[AGENTS.md](AGENTS.md)（设备安全红线、五大工程深水坑与仓库治理规范） · [docs/data-contract.md](docs/data-contract.md)（已冻结的数据契约 v1.0） · [docs/01-phase3-handover.md](docs/01-phase3-handover.md)（Phase 3 架构规范） · [docs/00-handover-baseline.md](docs/00-handover-baseline.md)（交接基线原稿）

---

## 目标硬件与环境

| 项目 | 规格 |
| :--- | :--- |
| 机型 / SoC | 魅族 21（`M2461`） / Snapdragon 8 Gen 3（`SM8650` / `pineapple`） |
| GPU / NPU | Adreno 750（OpenCL `/vendor/lib64/libOpenCL.so`） / Hexagon **v75**（HTP Unsigned PD + `ION_ZERO_COPY`） |
| 相机阵列 | 主摄 200MP 三星 HP3（Cam 0，1× / 2.0× ISZ，CFA = **`GBRG`**）、超广角 0.7×（Cam 3）、前摄（Cam 1） |
| 系统形态 | 混搭 ROM：`/system` 一加 15 ColorOS 17 移植包（`PLK110`） + `/vendor` 魅族 21 原厂，Kernel `6.1.194`，KernelSU `v3.3.1` |

---

## 核心特性（当前 `main` · `v1.6.0` / `Color Science v4.0`）

1. **四独立模式 + 统一 10-bit HLG10 RAW-to-GPU 取景预览**：
   - **拍照**：Adreno 750 OpenCL 全链路多帧对齐/维纳融合 + `1.5× (27MP)` 手持亚像素多帧超分 + Hexagon HTP v75 `W8A16` 保真降噪（`PMRID_HP3_ELD_v1` / `PMRID_HP3_ISZ_v1` 双上下文 `ION_ZERO_COPY` 零开销切换）+ **全量 GPU OpenCL Stage-3**（RCD + 紫边消除 + FCS + Display P3 **ISO 21496-1 Ultra HDR JPEG**，27MP 8 帧引擎冷启动端到端 **`1.66 s`**，OpenCL 磁盘二进制缓存冷启 **`36 ms`**，`cl_alloc = 0.0 ms`）。
   - **实况（4:3 Open Gate Live Photo / Android Motion Photo v2）**：底层持续运行 `4000×3000 RAW10 @ 30fps`，Pass 2 直出编码器与预览 Surface，维护 3 秒共享 `HEVC Main10 HLG10 (2560×1920)` + 48kHz 立体声 AAC 环形 GOP 缓存与 6 槽 Off-Heap 引用计数 RAW10 帧池；支持 **1.5s 内重叠连拍零拷贝复用**、延迟 12MP Ultra HDR 封面算图（30.0fps 零丢帧）、总体积控在 **< 10 MB**（实测 `~8.0 MiB`），ColorOS 相册 / Google Photos / 小红书原生识别。
   - **视频（4:3 Open Gate RAW-to-GPU）**：默认 4:3 Open Gate `3840×2880`（支持热切 16:9 4K），绕过原厂 ISP 锐化涂抹，Adreno 750 GLES 3.2 Full-FP16 Pass 2 直出实时显影为 **10-bit HLG10 HEVC Main10（60–240 Mbps）** + 48kHz 立体声 AAC；独立起录线程 + 实时 VPU 调度，实测开录首秒即 **31/30 fps、单帧 GPU `4.9–5.5 ms`、全程 `0` 丢帧**。
   - **快速视频**：ISP 4K60 HLG10 低功耗直出（关锐化/最小降噪）。
2. **Color Science v4.0 & 所见即所得预览**：
   - **Google HDR+ Auto-ETTR + 全局主体锚定测光**（人脸 > 点按 > 平滑中心高斯几何均值，`<1%` 点光源免疫）+ **CIE 1960 `tanh` 软饱和自然白平衡**（支持 `0.00–1.00` 氛围强度滑块与 `WB 自然 / WB 还原` 快捷切换）。
   - **全局保色相自然饱和度（Vibrance `0.00–1.00`，步进 `0.05`）**：同步作用于拍照、实况与视频三模式，优先提振低饱和色彩、保护肤色，并在 Display P3 / BT.2020 色域边缘实施等比钳位确保 **0° 色相偏移**。
   - **v4.0 专项色彩校准**：浅黄木纹去微绿提纯 + 浅青蓝海水 `0.30` 定标青绿回正与通透明度微提；拍照/实况/视频三模式共享统一 **10-bit HLG10 HNCS** 取景预览与成片反差/饱和度对齐。
3. **独立 App（`com.sm8650.openisp`，Gradle + Compose + `mochi-compose`）**：
   - 哈苏 `#F26E22` 深色专业交互，主界面全量统一至 **`mochi-compose:0.7.0`** 深色组件（`MochiChip`、`MochiIconButton`、`MochiButton`、`MochiSegmentedControl`），配备**对齐档位中心的自由停靠连续变焦胶囊**（`0.7× / 1× / 2× / 5×` 轻点切档、滑动无级变焦且松手精确停留、顶部状态行实时焦段与右上角非预设倍率常驻显示）、ISO/快门/EV 刻度拨盘、双轴水平仪、非遮挡机身状态 LED 指示灯、缩略图默认优先以 Google Photos 打开与独立相机显影设置页。

---

## 里程碑进度

| 里程碑 | 阶段 | 核心目标与实测结果 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0–M2** | Phase 0–1 | 设备摸底（**GO**）+ HP3 `1.0×` ELD 标定（`R²=0.999992`）+ `PMRID_HP3_ELD v1` 盲测（细节保留 `0.96–0.99`） | 已完成（`v0.1.0`–`v0.2.0`） |
| **M3** | Phase 2A–2D | `W8A16` HTP v75 编译 + C++17 引擎 + OpenCL 并行 FFT / 2-slot ION 加速（端到端 `~1.34–1.56 s`） | 已完成（`v0.3.0`–`v0.5.0`） |
| **M4** | Phase 3A/3B & 多摄 | 独立 App `com.sm8650.openisp`、RCD 去马赛克、HNCS Display P3 + ISO 21496-1 Ultra HDR、`2.0× ISZ` & `0.7× UW` 标定 | 已完成（`v0.6.0`–`v0.9.0`） |
| **M5** | IQ 专项 Q1–Q4 & 27MP MFSR & P0–P2 精调 | `PMRID_HP3_ISZ_v1`、高光重建+紫边消除、EV100 Auto-ETTR、27MP MFSR、空间 $N_{\text{eff}}(x,y)$ + ELD SNR 融合、8 邻域 DPC、Stage-3 软肩/夜景反差保护与 JPEG Q92 | 已完成（`v1.1.0`） |
| **M5+** | 全局测光曝光、自然氛围白平衡与零裁剪边缘去杂色 | 纯全局 ROI 锚定测光、CIE 1960 `tanh` 自然白平衡 + 氛围强度滑块、Stage-1/3 零裁剪边缘杂色根治、`mochi-compose` 哈苏 UI 重构 | 已完成（`v1.2.0`–`v1.4.1`） |
| **M6** | 4:3 Open Gate RAW 视频、10-bit HLG10 实况照片与 Color Science v4.0 | 4:3 Open Gate 10-bit HLG10 RAW-to-GPU 视频、Android Motion Photo v2 实况（12MP Ultra HDR + 2560×1920 HLG10 HEVC `<10 MB` + 30fps 零掉帧重叠连拍）、三模式统一 HLG10 预览、全局保色相 Vibrance 与 v4.0 木纹/青蓝定标 | 已完成（`v1.5.0`） |
| **M7** | App & 引擎性能专项优化 | 全量 GPU OpenCL Stage-3（RCD+Defringe+FCS+MFSR+HNCS，27MP 8 帧引擎冷启动 `3.70s → 1.66s` / `2.2×`）、OpenCL 二进制缓存（`36 ms`）与异步预分配（`cl_alloc=0 ms`）、拍照半分辨率预览（4× 省带宽）、视频/实况 Pass 2 直出与独立起录线程（4:3 Open Gate 首秒 `31/30fps`、`GPU 4.9ms`、`0 drop`）、192MB 内存池修复与切模式异步化 | 已完成（`v1.6.0`） |
| **M7+** | JDD-v2 + 端到端 1.0s 性能优化与取景框流畅度 | Stage-2 ARM64 NEON + 4T（绑核 `cpu2-5` 让出 `cpu7`）、OpenCL UMA 零拷贝 + Adreno 750 `half`/`half2`/`half4`（align `3.54×`、PSNR `82.40 dB`）、27MP 实拍 **`engine_total = 1007.1 ms`**；EGL 高优先级 + 8 帧连拍零拷贝喂 `previewGl` + `wiener_32x32` 8 分片（单次 `11.89 ms`，Bit-Exact） | 已完成（**当前 `main`**） |
| **M8** | 实时视频降噪（已止损结项） / `SpectraLab` 胶片模拟 | `exp/npu-video-denoise` 已完成 AHB 零拷贝链路验真并正式止损结项（默认关闭 NPU，保留 `CS_RGBA16F` Compute PASS0 Bayer DPC）；Halation / Bloom + 3D `.cube` LUT + 颗粒 + 暗角规划中 | 已结项 / 规划中 |

---

## 关键报告链接

- 性能与取景框流畅度专项（P0 NEON+4T / P1-P2 OpenCL `half` / 8 分片防卡顿）：[reports/perf_stage2_neon_and_merge_ocl.md](reports/perf_stage2_neon_and_merge_ocl.md)
- Open Gate 实时 NPU 视频降噪止损结项纪要：[reports/video_denoise_phase2_train.md](reports/video_denoise_phase2_train.md)
- 基础画质专项（Q1–Q4、27MP、P0–P2 自适应精调 & 全局测光/自然白平衡）：
  - 全局主体锚定测光与人眼色适应自然白平衡：[reports/global_metering_atmosphere_wb.md](reports/global_metering_atmosphere_wb.md) · 规范：[docs/02-global-metering-atmosphere-wb.md](docs/02-global-metering-atmosphere-wb.md)
  - P0 空间 $N_{\text{eff}}(x,y)$ + ELD 信噪比统一驱动降噪：[reports/iq_p0_spatial_neff_snr_blend.md](reports/iq_p0_spatial_neff_snr_blend.md)
  - P1 前置 8 邻域 DPC + EV100 Auto-ETTR + 超广 10–12 帧：[reports/iq_p1_dpc_ettr_uw.md](reports/iq_p1_dpc_ettr_uw.md)
  - P2 Stage-3 软肩/夜景反差保护 + 27M Ultra HDR JPEG Q88–Q95 A/B：[reports/iq_p2_stage3_jpeg_eval.md](reports/iq_p2_stage3_jpeg_eval.md)
  - Q1 `2.0× ISZ` NPU 微调与双上下文切换：[reports/iq_q1_isz_npu_v1.md](reports/iq_q1_isz_npu_v1.md)
  - Q2 色度感知高光重建与紫边消除：[reports/iq_q2_hlrec_defringe.md](reports/iq_q2_hlrec_defringe.md)
  - Q3 Auto-ETTR + 局部暗部提亮：[reports/iq_q3_hdrplus_ettr.md](reports/iq_q3_hdrplus_ettr.md)
  - Q4 手持亚像素傅里叶 MFSR：[reports/iq_q4_handheld_mfsr.md](reports/iq_q4_handheld_mfsr.md)
  - `1.5× (27MP)` 手持超分默认模式：[reports/mfsr_1_5x_27mp.md](reports/mfsr_1_5x_27mp.md)
  - 50MP (`8000×6000`) RAW 真机探针（NO-GO 实证）：[reports/50mp_m0_probe.md](reports/50mp_m0_probe.md)
- Phase 0–3 历史报告：
  - [reports/phase0_device_probe.md](reports/phase0_device_probe.md) · [reports/phase1_eld_v1_blind_test.md](reports/phase1_eld_v1_blind_test.md) · [reports/phase2_pmrid_htp_device_benchmark.md](reports/phase2_pmrid_htp_device_benchmark.md) · [reports/phase2c_cpp_engine_prototype.md](reports/phase2c_cpp_engine_prototype.md) · [reports/phase2d_engine_optimization.md](reports/phase2d_engine_optimization.md) · [reports/phase3a-app-mvp-verification.md](reports/phase3a-app-mvp-verification.md) · [reports/phase3b-hncs-hdr-verification.md](reports/phase3b-hncs-hdr-verification.md)

---

## 仓库目录导航

```text
sm8650-open-isp/
├── README.md                 # 项目总览与里程碑
├── AGENTS.md                 # 协作规则、设备红线与五大工程坑
├── CHANGELOG.md              # 里程碑与关键决策日志
├── docs/                     # 数据契约 v1.0、50MP 调研规划、交接文档与 ADR
├── scripts/                  # phase0 探针、qnn_export、qnn_bench、data_capture
├── research/                 # PC 端离线盲测、HP3/UW ELD 标定微调与 MFSR 原型
├── engine/                   # 端侧 C++/OpenCL/QNN 引擎（api / core / gpu / npu / develop / cli / tests）
├── app/
│   ├── openisp/              # 独立计算摄影 App（com.sm8650.openisp，Gradle + Compose + mochi-compose）
│   └── raw_burst_capture/    # 标定与采图专用 Camera2 工具（com.sm8650.rawburst）
├── third_party/              # 上游开源项目清单与引用策略
├── manifests/                # SDK 版本（QAIRT/NDK/CMake）、权重 SHA256 与 1.0x/2.0x/0.7x 噪声标定 JSON
├── reports/                  # 阶段门禁报告与对比缩略图
└── local_data/               # 本地大文件隔离区（除 README 外全被 .gitignore 忽略）
```

---

## 快速约定

- 所有大文件（`.dng` / `.raw` / 权重 / `.onnx` / `.bin` / `.so` / `.apk` / SDK）一律置于 `local_data/`，严禁提交到 Git。
- Windows 下已通过 `.gitattributes` 强制源码与脚本为 `LF` 换行，确保推送至手机的 shell 脚本可执行。
- 详细分支、提交与设备安全红线规范见 [AGENTS.md](AGENTS.md)。
