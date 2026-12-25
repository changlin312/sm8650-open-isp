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

## 核心特性（当前 `main`）

1. **真实、自然、零 AI 脑补**：多帧对齐、傅里叶维纳融合与亚像素多帧超分（MFSR）均为纯物理确定性算法；AI 仅用于 L1/L2 回归保真型 RAW 降噪（`PMRID_HP3_ELD_v1` + 2.0× ISZ 专属 `PMRID_HP3_ISZ_v1`，双模型共享 `ION_ZERO_COPY` 上下文，`0 ms` 零开销切换）。
2. **`1.5× (27MP)` 手持亚像素多帧超分（默认 `<1.99×` 自动启用）**：Adreno 750 OpenCL 结构张量各向异性核多帧重建 + SNR 门控拉普拉斯高频替换（`lap_hf +10.8% ~ +12.4%`、零彩噪增长），在 `1.0× ~ 1.99×` 变焦下输出 `4500×6000`（`1.5×` 变焦下直出 `3996×3000`），切至 `≥ 2.0× ISZ` / 超广 / 前摄时无感切回 `12M`。
3. **Google HDR+ Auto-ETTR + 全局主体锚定测光 + 人眼色适应自然白平衡 + 2.3 EV Ultra HDR**：自动根据亮度/ISO 实施全帧一致欠曝保护高光（最高 `-1.50 EV`，零跨曝光鬼影）；Stage 3 采用**纯全局单标量 ROI 测光**（人脸 > 点按 > 中心 35%，默认关闭局部暗部提亮并收敛额外饱和度，完整保留真实光影反差）、**CIE 1960 `tanh` 软饱和自然白平衡**（暖光去黄绿琥珀补偿，支持 App 顶部 `WB:自然 / WB:还原` 快捷切换）、色度感知高光重建、紫边消除与物理软拐点 **ISO 21496-1 Gain Map**（默认 `2.3 EV`）。
4. **独立 App（`com.sm8650.openisp`）**：支持 `27M / 12M` 切换、`0.7× / 1.0× / 2.0× ISZ` 独立镜头控制、专业手动（ISO / 快门 / EV）、点按测光对焦、后台双槽零拷贝异步处理、可选 16-bit DNG 保存，以及独立**相机与显影设置页**（JPEG `Q85–Q100` 质量调节、HDR 余量、白平衡/测光策略、连拍帧数、NPU 混合策略与一键恢复默认）。

---

## 里程碑进度

| 里程碑 | 阶段 | 核心目标与实测结果 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0–M2** | Phase 0–1 | 设备摸底（**GO**）+ HP3 `1.0×` ELD 标定（`R²=0.999992`）+ `PMRID_HP3_ELD v1` 盲测（细节保留 `0.96–0.99`） | 已完成（`v0.1.0`–`v0.2.0`） |
| **M3** | Phase 2A–2D | `W8A16` HTP v75 编译 + C++17 引擎 + OpenCL 并行 FFT / 2-slot ION 加速（端到端 `~1.34–1.56 s`） | 已完成（`v0.3.0`–`v0.5.0`） |
| **M4** | Phase 3A/3B & 多摄 | 独立 App `com.sm8650.openisp`、RCD 去马赛克、HNCS Display P3 + ISO 21496-1 Ultra HDR、`2.0× ISZ` & `0.7× UW` 标定 | 已完成（`v0.6.0`–`v0.9.0`） |
| **M5** | IQ 专项 Q1–Q4 & 27MP MFSR & P0–P2 精调 | `PMRID_HP3_ISZ_v1`、高光重建+紫边消除、EV100 Auto-ETTR、27MP MFSR、空间 $N_{\text{eff}}(x,y)$ + ELD SNR 融合、8 邻域 DPC、Stage-3 软肩/夜景反差保护与 JPEG Q92 | 已完成（`v1.1.0`） |
| **M5+** | 全局测光曝光、自然氛围白平衡与零裁剪边缘去杂色 | 纯全局 ROI 锚定测光（人脸/点按/中心、`<1%` 点光源免疫、夜景 `BV` 衰减、关闭局部提亮+克制饱和度）、CIE 1960 `tanh` 软饱和自然白平衡 + 暖琥珀去黄绿补偿、App `WB:自然 / WB:还原` 切换、Stage-1/3 零裁剪边缘杂色根治（24/24 单测 PASS） | 已完成（**当前 `main` `v1.2.1`**） |
| **M6** | Phase 3C / 3D | SpectraLab 胶片模拟模式、基础录像模式（`VIDEO`） | 待推进 |

---

## 关键报告链接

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
│   ├── openisp/              # 独立计算摄影 App（com.sm8650.openisp，零 Gradle 极速构建）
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
