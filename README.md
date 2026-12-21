# sm8650-open-isp

面向 **魅族 21（`M2461` / 骁龙 8 Gen 3 / `SM8650`）** 的开源异构计算摄影管线：**Adreno 750 GPU** 负责纯物理多帧对齐与重建，**Hexagon HTP v75 NPU** 负责严格保真型（非生成式）RAW 降噪 / 联合去噪解拜耳，前中期以 **高纯净度 16-bit DNG + 极简预览 JPG** 作为核心交付物。

> 必读：[AGENTS.md](AGENTS.md)（设备安全红线、五大工程深水坑与仓库治理规范） · [docs/00-handover-baseline.md](docs/00-handover-baseline.md)（完整技术规划与交接基线）

---

## 目标硬件与环境

| 项目 | 规格 |
| :--- | :--- |
| 机型 / SoC | 魅族 21（`M2461`） / Snapdragon 8 Gen 3（`SM8650` / `pineapple`） |
| GPU / NPU | Adreno 750（Vulkan Compute / OpenCL） / Hexagon **v75**（HVX + HMX / HTP） |
| 主摄传感器 | 200MP 三星 HP3（现役 `mz21_cam_unlock v0.2.5-proto`，1× / 2.0× / 2.1× ISZ / 5×） |
| 系统形态 | 混搭 ROM：`/system` 一加 15 ColorOS 17 移植包 + `/vendor` 魅族 21 原厂，Kernel `6.1.194`，KernelSU `v3.3.1` |

---

## 核心设计原则

1. **真实、自然、零 AI 脑补**：多帧细节重建仅使用纯物理确定性算法（HDR+ 频域维纳融合 / Sabre 手持多帧核回归）；AI 仅用于 L1/L2 回归保真型 RAW 降噪或联合解拜耳。
2. **前中期专注纯净底片**：输出 16-bit Bayer DNG 或 Linear RGB DNG，与主力 AGC 9.6 的 DNG 在 Lightroom / Darktable 中同参数客观对照。
3. **复用成熟开源方案**：主攻 Camera2 RAW 采集、Adreno 750 GPU 加速与 Hexagon HTP v75 NPU 推理链路打通。

---

## 里程碑进度

| 里程碑 | 阶段 | 核心目标与门禁 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0** | 建仓与规范 | 初始化仓库、同步私有 GitHub、固化目录与安全红线 | 已完成 |
| **M1** | Phase 0 | 魅族 21 混搭系统只读摸底 + `qualcomm/NAFNet-DeNoise` HTP v75 `qnn-net-run` 首测 | 已完成（**GO**，`v0.1.0`） |
| **M2** | Phase 1 | 4 组实拍多帧 RAW 在 PC 端横向盲测（无 AI / PMRID / DemosaicNet vs AGC 9.6），冻结数据契约 | 进行中（盲测报告已产出，待拍板） |
| **M3** | Phase 2 | `W8A16` / `FP16` 量化 + 端侧独立 C++ CLI 引擎（`raw_pipe_cli`）真机验收 | 待开始 |
| **M4** | Phase 3 & 4 | 封装 `libmyrawpipe.so` 接入极简 Camera2 / PhotonCamera；远期按需 ELD 微调与 AgX/Filmic LUT | 待开始 |

---

## 仓库目录导航

```text
sm8650-open-isp/
├── README.md                 # 项目总览与里程碑
├── AGENTS.md                 # 协作规则、设备红线与五大工程坑
├── CHANGELOG.md              # 里程碑与关键决策日志
├── docs/                     # 交接基线、设备约束、数据契约与 ADR
├── scripts/                  # phase0 只读探针、qnn 压测、连拍数据拉取脚本
├── research/                 # Phase 1 PC 端离线盲测（Python / PyTorch / rawpy）
├── engine/                   # Phase 2 端侧 C++/NDK 引擎（raw_pipe_cli / libmyrawpipe.so）
├── app/                      # Phase 3 移动端拍照外壳（占位）
├── third_party/              # 上游开源项目清单与引用策略
├── manifests/                # 外部权重、数据集与 SDK 版本/SHA256 清单
├── reports/                  # 阶段门禁报告与轻量对比缩略图
└── local_data/               # 本地大文件隔离区（除 README 外全被 .gitignore 忽略）
```

---

## 快速约定

- 所有大文件（`.dng` / `.raw` / 权重 / `.onnx` / `.bin` / `.so` / SDK）一律置于 `local_data/`，严禁提交到 Git。
- Windows 下已通过 `.gitattributes` 强制源码与脚本为 `LF` 换行，确保推送至手机的 shell 脚本可执行。
- 详细分支、提交与数据清单规范见 [AGENTS.md](AGENTS.md)。
