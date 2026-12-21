# Phase 0.2 — SM8650 HTP v75 & GPU 官方验证与压测报告

- **日期**：2026-12-21
- **设备**：魅族 21（`461QYFDQ2247V` / `SM8650` / 混搭 ROM，`SELINUX=Enforcing`）
- **QAIRT SDK**：`2.53.0.261127`（清单见 [`manifests/sdk-versions.yml`](../manifests/sdk-versions.yml)）
- **隔离运行目录**：`/data/local/tmp/sm8650_open_isp/`（未触碰 `/vendor`、`/system`、`/data/adb/modules/` 或相册）
- **门禁结论**：**`PASS / GO` — Phase 0 全部通过，正式进入 Phase 1（实拍 RAW 采集与 PC 离线盲测）**

---

## 1. 官方 `qnn-platform-validator` 硬件与 FastRPC 验收（已完成）

复现脚本：[`scripts/qnn_bench/run_platform_validator.ps1`](../scripts/qnn_bench/run_platform_validator.ps1)

| 测试项 | 运行身份 | 硬件支持 | 运行库 | 核心单元测试 | 退出码 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DSP（Hexagon HTP v75, Unsigned PD）** | Root（`su -c`） | `Supported` | `Found`（`libadsprpc.so` + `libcdsprpc.so`） | **`Passed`**（`libQnnHtpV75CalculatorStub.so` `sum` 执行成功） | `0` |
| **GPU（Adreno 750 OpenCL）** | Root（`su -c`） | `Supported` | `Found` | **`Passed`**（OpenCL Vector addition 执行成功） | `0` |
| **DSP（Hexagon HTP v75, Unsigned PD）** | 非 Root `shell (uid=2000)` | `Supported` | `Found` | **`Passed`**（`libQnnHtpV75CalculatorStub.so` `sum` 执行成功） | `0` |

---

## 2. `qnn-net-run` × `NAFNet-DeNoise (W8A16)` 真机推理与温升压测（已完成）

- **模型来源**：Qualcomm AI Hub `nafnet_denoise-qnn_dlc-w8a16.zip`（SHA-256 见 [`manifests/checkpoints.sha256`](../manifests/checkpoints.sha256)）
- **编译脚本**：[`scripts/qnn_bench/compile_nafnet_v75.ps1`](../scripts/qnn_bench/compile_nafnet_v75.ps1)（**52 秒一次编过**）
  - 产物：`local_data/qnn_binaries/nafnet_denoise_w8a16_v75.bin`（**123,031,552 B / 117.3 MiB**）
  - 图名 / 平台：`graph_m1jc9p48` | **`socModel = 57`（SM8650）** | **`dspArch = 75`（HTP v75）**
  - 优化配置：`O3`、`VTCM = 8 MB`、`spillFill = 22,347,776 B`（21.3 MiB）、`perf_profile = burst`、`4 HVX threads`
  - 输入 / 输出：`image` / `denoised_image` — `QNN_DATATYPE_UFIXED_POINT_16` `[1, 256, 256, 3]`（NHWC，393,216 B）
- **压测脚本**：[`scripts/qnn_bench/run_nafnet_bench.ps1`](../scripts/qnn_bench/run_nafnet_bench.ps1)
- **原始日志**：`local_data/outputs/phase0_nafnet_bench_20261221_144748.txt`（已 `.gitignore`）

### 2.1 单 Tile 与多 Tile 耗时实测

| 用例 | 运行身份 | 退出码 | Init / Load (ms) | HTP Accelerator 纯执行 (ms) | RPC + QNN 端到端单次 (ms) | 进程总墙钟耗时 (ms) | 平均墙钟 / Tile (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`1` tile**（`basic` prof） | Root（`su -c`） | `0` | `40.19`（NetRun `64.60`） | **`22.22`**（含 wait `22.65`） | **`23.59`**（QNN `23.86`） | `479` | — |
| **`24` tiles**（`basic` prof） | Root（`su -c`） | `0` | `32.15`（NetRun `53.58`） | `22.35–22.82` | `23.55–23.89` | `1,092` | `45.5`（含写盘） |
| **`96` tiles**（≈ `6.29 MP`） | Root（`su -c`） | `0` | — | — | — | **`3,252`** | `33.9`（含写盘） |
| **`192` tiles**（≈ **`12.58 MP`**） | Root（`su -c`） | `0` | — | — | — | **`7,027`** | `36.6`（含写盘） |
| **`1` tile** | 非 Root `shell (uid=2000)` | **`0`** | — | — | — | — | 与 Root **逐字节一致** |

> **算力换算意义重大**：本测试的 `NAFNet-DeNoise` 是 **~116M 参数 / ~63.5 GMACs/tile** 的重量级 sRGB 去噪网络（纯 NPU 计算 192 tiles ≈ `4.34 s`）。而我们 Phase 1/2 计划选用的 **移动端保真型 RAW 降噪（如 `PMRID`，约 1–5M 参数）** 计算量要小 **10–30×**，在 SM8650 HTP v75 上跑完一整张 12MP 融合后 Bayer RAW 预计仅需 **数百毫秒级**，完全满足实战拍照体验！

### 2.2 数值正确性与去噪实效校验（合成含噪渐变图 `σ=0.04`）

| 指标 | 输入（含噪 `uint16`） | HTP v75 输出（反量化后） | 说明 |
| :--- | :--- | :--- | :--- |
| 字节数 / 形状 | `393,216 B` (`256×256×3`) | `393,216 B` (`256×256×3`) | 完全匹配 |
| `min / max / mean / std` | `0 / 65535 / 31128.8 / 14967.1` | `6918 / 60970 / 32744.0 / 13218.4` | 100% 非零，48,866 唯一值 |
| **Root vs 非 Root 一致性** | — | **`True`（`max_abs_diff = 0`）** | 逐位完全一致 |
| **PSNR（相对无噪参考）** | `27.95 dB` | **`34.88 dB`**（**`+6.93 dB`**） | 噪声 RMSE `0.04004 → 0.01803` |

### 2.3 机身温升记录（连续跑完 313 tiles / ~20.5 MP 后）

| 温度传感器 | 压测前 | 压测后 | 温升 ΔT |
| :--- | :--- | :--- | :--- |
| `nsphvx-0 / nsphvx-1` | `37.2°C / 37.6°C` | `64.7°C / 65.1°C` | `+27.5°C`（确认 HVX 满载） |
| `nsphmx-0` | `36.0°C` | `62.8°C` | `+26.8°C`（确认 HMX 满载） |
| `skin-msm-therm` | `31.7°C` | `32.8°C` | **`+1.1°C`** |
| `battery` | `28.0°C` | `28.0°C` | **`0.0°C`** |

---

## 3. 避坑记录与 Phase 0 总结

1. **QNN DLC 优先于 QDQ ONNX**：AI Hub 导出的 `nafnet_denoise-onnx-w8a16.zip` 含 3,251 节点 / 2,512 个 QDQ 算子，`qairt-converter 2.53.0` 会卡死（即使加 `--onnx_skip_simplification`）；改下官方原生 `QNN DLC` 后 52 秒即可编出 HTP v75 `.bin`。
2. **离线编译 JSON 键名**：QAIRT `2.53.0` 要求 `"graph_names": ["graph_m1jc9p48"]` 且使用 `"soc_id": 57`（而非 `soc_model`）。
3. **非 Root `shell (uid=2000)` 完整可用**：不仅 `qnn-platform-validator` 通过，完整的 117 MB `W8A16` NAFNet 推理也在非 Root `shell` 下返回 `EXIT_CODE=0` 且与 Root 输出逐位一致。Phase 3 只需再验证 `untrusted_app` SELinux 策略。
4. **FastRPC 调度开销极低**：单次推理总耗时 `23.59 ms` vs HTP 纯计算 `22.22 ms`，RPC + Host 开销仅 `~1.3 ms`。

---

## 4. 下一步（进入 M2 / Phase 1）

1. 合并 `feat/phase0-htp-bench` 回 `main`；
2. 敲定魅族 21 多帧 RAW 连拍采集方案，拍摄 4 组典型难场景（极暗光高 ISO、2.1× ISZ 建筑细密纹理、室内织物/人像、大光比逆光）+ AGC 9.6 同场景对照；
3. 核验 `1×` 与 `2.1× ISZ` 实拍 DNG 的实际 `CFAPattern`（已知静态为 `GBRG`），搭建 PC 端离线盲测管线对比 `无AI / PMRID / DemosaicNet` vs `AGC 9.6`。
