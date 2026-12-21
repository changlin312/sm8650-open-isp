# Phase 2A — `PMRID_HP3_ELD v1` 导出、`W8A16` 量化与 SM8650 HTP v75 编译报告

- **日期**：2026-12-21
- **分支**：`feat/phase2-pmrid-htp-v75`（基于 `v0.2.0` / `aaff4a8`）
- **工具链**：QAIRT `2.53.0.261127`，`sm8650-qairt` (`onnx 1.16.1`, Python 3.10) + `sm8650-research` (`torch 2.6.0+cu124`)
- **量化策略**：严守 `AGENTS.md` 红线，采用 **`W8A16`**（INT8 per-channel 权重 + 16-bit 激活 + 32-bit 偏置），禁止 RAW 激活全 INT8。

## 1. 导出与编译产物（`local_data/`，不入 Git）

| 产物 | 大小 | SHA-256（前 16 位） | 说明 |
| :--- | :---: | :---: | :--- |
| `pmrid_hp3_eld_v1_best.pth` | `4,184,006 B` (3.99 MiB) | `ca4d7dc5f28c9c6d` | `v0.2.0` 归档 PyTorch 权重 |
| `pmrid_hp3_eld_v1_256.onnx` | `4,165,347 B` (3.97 MiB) | `e6353e18841e15c9` | 静态 `[1,4,256,256]` FP32, opset 13, 149 节点 |
| `pmrid_hp3_eld_v1_fp32.dlc` | `4,356,816 B` (4.15 MiB) | — | 图名 `pmrid_hp3_eld_v1_fp32`，`1,169M MACs`，`919,604` 参数 |
| `pmrid_hp3_eld_v1_w8a16.dlc` | `1,945,160 B` (1.86 MiB) | `97e603f9b2614461` | 32 组真实 HP3 tile 校准，`uFxp_16` 激活 + per-channel 权重 |
| `pmrid_hp3_eld_v1_w8a16_v75.bin` | **`1,847,296 B` (1.76 MiB)** | `d345c430d5b3737a` | SM8650 HTP v75 Context Binary（比 NAFNet `117.3 MiB` 小 **66×**） |

### HTP v75 Context Binary 元数据（`pmrid_eld_v1_v75_info.json`）

- `socModel`: **`57`** (SM8650 / pineapple)
- `dspArch`: **`75`** (Hexagon HTP v75)
- `optimizationLevel`: **`3`** (`O3`)，**`vtcmSize`: `8 MB`**
- `ioTensorSize`: **`1,048,576 B` (1.0 MiB)**
- `constSize`: **`1,556,480 B` (1.48 MiB)**
- `opDataSize`: **`747,264 B` (0.71 MiB)**
- `spillFillBufferSize`: **`8,978,432 B` (8.56 MiB)**
- `graphInputs`: `input_rggb [1,4,256,256] UFIXED_POINT_16` (`scale=0.057987, offset=-16`)
- `graphOutputs`: `output_rggb [1,4,256,256] UFIXED_POINT_16` (`scale=0.058124, offset=-20`)
- 算子覆盖：`Conv2d, DepthWiseConv2d, ElementWiseNeuron, Eltwise_Binary, Transpose, TransposeConv2d`（100% HTP v75 原生支持）

## 2. PC 端精度验证（4 组留出实拍 HP3 测试 Tile）

通过 [`scripts/qnn_export/verify_pmrid_w8a16_pc.py`](../scripts/qnn_export/verify_pmrid_w8a16_pc.py) 调用 `qnn-net-run.exe`，将输出反变换回线性 `[0, 1]` Bayer 域（`× 959 DN`）后与 `PyTorch FP32` 逐像素对比：

### `QNN FP32 (QnnCpu.dll)` vs `PyTorch FP32`（转换等价性）

| 场景 | ISO | `N_eff` | Linear PSNR | MAE (DN) | MaxAbs (DN) | Bias R/Gr/Gb/B (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | 1497 | 6.51 | **120.00 dB** | 0.0000 | 0.0001 | `-0.0000/-0.0000/+0.0000/+0.0000` |
| `isz21` | 1881 | 6.26 | **120.00 dB** | 0.0000 | 0.0002 | `-0.0000/+0.0000/+0.0000/-0.0000` |
| `indoor` | 1563 | 6.47 | **120.00 dB** | 0.0000 | 0.0001 | `-0.0000/-0.0000/-0.0000/-0.0000` |
| `backlit` | 1519 | 6.56 | **120.00 dB** | 0.0000 | 0.0001 | `-0.0000/-0.0000/-0.0000/+0.0000` |

### `QNN W8A16 (QnnHtp.dll)` vs `PyTorch FP32`（量化精度门禁 `≥ 48 dB`）

| 场景 | ISO | `N_eff` | Linear PSNR | MAE (DN) | MaxAbs (DN) | Bias R/Gr/Gb/B (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | 1497 | 6.51 | **71.67 dB** | 0.1771 | 8.8787 | `+0.0004/+0.0988/-0.0241/+0.0149` |
| `isz21` | 1881 | 6.26 | **71.44 dB** | 0.1988 | 4.5511 | `-0.0014/+0.1219/-0.0377/+0.0243` |
| `indoor` | 1563 | 6.47 | **70.78 dB** | 0.1852 | 13.8973 | `-0.0051/+0.0913/-0.0111/+0.0108` |
| `backlit` | 1519 | 6.56 | **71.49 dB** | 0.1936 | 1.5854 | `+0.0037/+0.1143/-0.0201/+0.0223` |

- **平均 Linear PSNR：`71.35 dB`**（高出 `48 dB` 门禁 **`+23.35 dB`**），无 NaN/Inf。
- **通道偏置观察**：`R/Gb/B` 通道偏置仅 `±0.02–0.04 DN`，`Gr` 存在轻微 `+0.09~+0.12 DN` 恒定偏置（约 10-bit 满量程的 `0.012%`，肉眼不可察）。后续在 Phase 2B 上机实测时可顺带测试 `sqnr` / `percentile` 激活校准或 `Gr/Gb` 均衡检查，尝试将该偏置进一步压至 `< 0.05 DN`。

## 3. 下一步（Phase 2B，待魅族 21 再次连接）

1. 将 `pmrid_hp3_eld_v1_w8a16_v75.bin`（仅 1.76 MiB）与 4 组测试 `.raw` 推送到魅族 21；
2. 用 `qnn-net-run`（Unsigned PD，root + non-root `shell` 双路径）实测单 tile (`512×512` Bayer) 与整幅 12MP (`48 tiles`, 含重叠) 的 **HTP v75 延迟、功耗、温升与 PC 仿真一致性**；
3. 开始搭建 `engine/` 下 C++ / JNI 异构管线原型（Adreno 750 OpenCL/Vulkan `HDR+` 对齐融合 + `KSigma` ↔ Hexagon `HTP v75` `PMRID_HP3_ELD v1` 推理）。
