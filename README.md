# sm8650-open-isp

面向 **魅族 21（`M2461` / 骁龙 8 Gen 3 / `SM8650`）** 的开源异构计算摄影管线：**Adreno 750 GPU** 负责纯物理多帧对齐与重建，**Hexagon HTP v75 NPU** 负责严格保真型（非生成式）RAW 降噪，前中期以 **高纯净度 16-bit DNG + 极简预览 JPG** 作为核心交付物。

> 必读：[AGENTS.md](AGENTS.md)（设备安全红线、五大工程深水坑与仓库治理规范） · [docs/data-contract.md](docs/data-contract.md)（已冻结的数据契约 v1.0） · [docs/01-phase3-handover.md](docs/01-phase3-handover.md)（**Phase 3 交接与架构规范**） · [docs/00-handover-baseline.md](docs/00-handover-baseline.md)（交接基线原稿）

---

## 目标硬件与环境

| 项目 | 规格 |
| :--- | :--- |
| 机型 / SoC | 魅族 21（`M2461`） / Snapdragon 8 Gen 3（`SM8650` / `pineapple`） |
| GPU / NPU | Adreno 750（OpenCL `/vendor/lib64/libOpenCL.so`） / Hexagon **v75**（HTP Unsigned PD + `ION_ZERO_COPY`） |
| 主摄传感器 | 200MP 三星 HP3（现役 `mz21_cam_unlock v0.2.5-proto`，1× / 2.0× / 2.1× ISZ / 5×，CFA = **`GBRG`**） |
| 系统形态 | 混搭 ROM：`/system` 一加 15 ColorOS 17 移植包（`PLK110`） + `/vendor` 魅族 21 原厂，Kernel `6.1.194`，KernelSU `v3.3.1` |

---

## 核心设计原则

1. **真实、自然、零 AI 脑补**：多帧细节重建仅使用纯物理确定性算法（HDR+ 频域维纳融合）；AI 仅用于 L1/L2 回归保真型 RAW 降噪（`PMRID_HP3_ELD v1`）。
2. **前中期专注纯净底片**：输出 16-bit 无压缩 Bayer DNG，与 PC 离线参考和主力 AGC 9.6 同参数客观对照。
3. **非 Root 可运行架构**：GPU OpenCL 与 NPU HTP v75 Unsigned PD 均已验证在普通非 Root `shell (uid=2000)` + `SELinux=Enforcing` 下满血运行。

---

## 里程碑进度

| 里程碑 | 阶段 | 核心目标与实测结果 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0** | 建仓与规范 | 初始化仓库、同步 GitHub、固化目录与安全红线 | 已完成 |
| **M1** | Phase 0 | 魅族 21 只读摸底 + `NAFNet-DeNoise` HTP v75 `qnn-net-run` 首测 | 已完成（**GO**，`v0.1.0`） |
| **M2** | Phase 1 | 4 组实拍盲测 + `RawBurst v0.2.0` + HP3 `1.0x` ELD 噪声标定（`R²=0.999992`）+ `PMRID_HP3_ELD v1` 微调盲测（细节保留 `0.96–0.99`） | 已完成（**PASS**，`v0.2.0`） |
| **M3a** | Phase 2A/2B | `PMRID_HP3_ELD v1 W8A16` 导出量化（`1.76 MiB`）+ 真机 HTP v75 基准（**`1.07 ms/tile`**, 12MP **`~67 ms`** 纯算力, **`77.55 dB`**, Non-Root Bit-Exact） | 已完成（**PASS**，`v0.3.0`） |
| **M3b** | Phase 2C | `engine/` C++17 异构原型真机闭环（**`ION_ZERO_COPY` `94.73 ms`/12MP**, Stage-2 **`78.57 dB`**, OpenCL HDR+ **`63.63 dB`**, E2E **`64.06 dB`**），冻结数据契约 v1.0 | 已完成（**PASS**，`v0.4.0`） |
| **M3c** | Phase 2D | Adreno 750 OpenCL 并行 FFT / 协同对齐 + Stage-2 双缓冲 ION 流水加速（**稳态 HDR+ `~1.15–1.37s`、`Stage-2 192.7ms`、端到端 `~1.34–1.56s`，`6.5–7.5×` 提速**，精度无损） | 已完成（**PASS**，`v0.5.0`） |
| **M4** | Phase 3 | 独立 App `com.sm8650.openisp`（3A MVP C API / 3B 哈苏 HNCS 取向 ISO 21496-1 HDR / 3C SpectraLab 胶片模拟 / 3D 最简录像），见 [docs/01-phase3-handover.md](docs/01-phase3-handover.md) | 交接就绪（新对话启动） |

---

## 关键报告链接

- Phase 0 设备摸底：[reports/phase0_device_probe.md](reports/phase0_device_probe.md)
- Phase 1 HP3 ELD v1 盲测：[reports/phase1_eld_v1_blind_test.md](reports/phase1_eld_v1_blind_test.md)
- Phase 2B HTP v75 基准：[reports/phase2_pmrid_htp_device_benchmark.md](reports/phase2_pmrid_htp_device_benchmark.md)
- Phase 2C C++ 异构引擎真机报告：[reports/phase2c_cpp_engine_prototype.md](reports/phase2c_cpp_engine_prototype.md)
- Phase 2D 端到端加速优化报告：[reports/phase2d_engine_optimization.md](reports/phase2d_engine_optimization.md)

---

## 仓库目录导航

```text
sm8650-open-isp/
├── README.md                 # 项目总览与里程碑
├── AGENTS.md                 # 协作规则、设备红线与五大工程坑
├── CHANGELOG.md              # 里程碑与关键决策日志
├── docs/                     # 冻结数据契约 v1.0、交接基线、设备约束与 ADR
├── scripts/                  # phase0 探针、qnn_export、qnn_bench、data_capture
├── research/                 # Phase 1 PC 端离线盲测与 HP3 ELD 标定微调
├── engine/                   # Phase 2 端侧 C++/NDK 引擎（raw_pipe_cli / libmyrawpipe.so）
├── app/                      # Camera2 采集工具（raw_burst_capture v0.2.0）
├── third_party/              # 上游开源项目清单与引用策略
├── manifests/                # SDK 版本（QAIRT/NDK/CMake）、权重 SHA256 与 HP3 噪声标定 JSON
├── reports/                  # 阶段门禁报告与对比缩略图
└── local_data/               # 本地大文件隔离区（除 README 外全被 .gitignore 忽略）
```

---

## 快速约定

- 所有大文件（`.dng` / `.raw` / 权重 / `.onnx` / `.bin` / `.so` / SDK）一律置于 `local_data/`，严禁提交到 Git。
- Windows 下已通过 `.gitattributes` 强制源码与脚本为 `LF` 换行，确保推送至手机的 shell 脚本可执行。
- 详细分支、提交与数据清单规范见 [AGENTS.md](AGENTS.md)。
