# Phase 0.2 — SM8650 HTP v75 & GPU 官方验证与压测报告

- **日期**：2026-12-21
- **设备**：魅族 21（`461QYFDQ2247V` / `SM8650` / 混搭 ROM，`SELINUX=Enforcing`）
- **QAIRT SDK**：`2.53.0.261127`（清单见 [`manifests/sdk-versions.yml`](../manifests/sdk-versions.yml)）
- **隔离运行目录**：`/data/local/tmp/sm8650_open_isp/qnn_validator/`（未触碰 `/vendor`、`/system`、`/data/adb/modules/` 或相册）
- **复现脚本**：[`scripts/qnn_bench/run_platform_validator.ps1`](../scripts/qnn_bench/run_platform_validator.ps1)
- **原始日志**：`local_data/outputs/phase0_qnn_validator_20261221_030856.txt`（已 `.gitignore`）

---

## 1. 官方 `qnn-platform-validator` 硬件与 FastRPC 验收（已完成）

| 测试项 | 运行身份 | 硬件支持 | 运行库 | 核心单元测试 | 退出码 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DSP（Hexagon HTP v75, Unsigned PD）** | Root（`su -c`） | `Supported` | `Found`（`libadsprpc.so` + `libcdsprpc.so`） | **`Passed`**（`libQnnHtpV75CalculatorStub.so` `sum` 执行成功） | `0` |
| **GPU（Adreno 750 OpenCL）** | Root（`su -c`） | `Supported` | `Found` | **`Passed`**（OpenCL Vector addition 执行成功） | `0` |
| **DSP（Hexagon HTP v75, Unsigned PD）** | 非 Root `shell (uid=2000)` | `Supported` | `Found` | **`Passed`**（`libQnnHtpV75CalculatorStub.so` `sum` 执行成功） | `0` |

### 关键结论
1. **混搭 ROM 下 `Hexagon HTP v75` + `CDSP_UNSIGNED_PD` 全链路彻底打通！** QAIRT `2.53.0` 的 `libQnnHtpV75CalculatorStub.so` + `hexagon-v75/unsigned/libCalculator_skel.so` 已在真机 cDSP 上成功完成远端 RPC 计算并返回结果。
2. **重要发现（Phase 3 利好）**：虽然 `/dev/adsprpc-smd` 对 `shell (uid=2000)` 显示为 `r=yes w=no`（`0664 system:system`），但 FastRPC 驱动通过 `open(O_RDONLY)` + `ioctl` 工作，因此 **非 Root 的 `shell` 也能直接跑通 DSP 单元测试**。Phase 3 只需进一步确认普通 `untrusted_app` SELinux 域是否也被放行。
3. **SELinux AVC**：`qnn-platform-validator` 全程零 FastRPC / cDSP / QNN AVC 拒绝（`dmesg` 仅见一条无关的 `standby_monitor` 读取 `cdsp_compact` 记录）。

---

## 2. `qnn-net-run` × `NAFNet-DeNoise (W8A16)` 推理延迟与温升压测（待连机执行）

- **状态**：**`READY`（context binary 已编译校验完毕，待重连魅族 21 实测）**
- **模型来源**：Qualcomm AI Hub `nafnet_denoise-qnn_dlc-w8a16.zip`（SHA-256 见 [`manifests/checkpoints.sha256`](../manifests/checkpoints.sha256)）
- **编译与校验结果**（`QAIRT 2.53.0.261127` / [`compile_nafnet_v75.ps1`](../scripts/qnn_bench/compile_nafnet_v75.ps1)）：
  - 产物：`local_data/qnn_binaries/nafnet_denoise_w8a16_v75.bin`（**123,031,552 B / 117.3 MiB**）
  - 图名 / 目标架构：`graph_m1jc9p48` | **`socModel = 57`（SM8650）** | **`dspArch = 75`（HTP v75）**
  - 优化配置：`optimizationLevel = 3`、`vtcmSize = 8 MB`、`spillFillBufferSize = 22,347,776 B`（21.3 MiB）
  - 输入：`image` — `QNN_DATATYPE_UFIXED_POINT_16` `[1, 256, 256, 3]`（NHWC，scale=`1.5259e-5`，offset=`0`，393,216 B）
  - 输出：`denoised_image` — `QNN_DATATYPE_UFIXED_POINT_16` `[1, 256, 256, 3]`（NHWC，scale=`1.6620e-5`，offset=`-3565`，393,216 B）
- **避坑记录**：AI Hub 的 ONNX QDQ 包（3,251 节点 / 2,512 个 QDQ 算子）会导致 `qairt-converter 2.53.0` 卡死（即使加 `--onnx_skip_simplification`）；改下官方原生 `QNN DLC` 后 52 秒即可编出 HTP v75 `.bin`。
- **执行脚本**：[`scripts/qnn_bench/run_nafnet_bench.ps1`](../scripts/qnn_bench/run_nafnet_bench.ps1)（覆盖 `1 / 24 / 96 / 192` tile、`basic` profiling、温升监控、输出 sanity check、以及非 Root `shell` 单帧复核）
- **待测指标**：
  - 单 `256×256` tile HTP 加速器耗时（ms）vs 端到端 Host+RPC 耗时（ms）
  - 连续 `24 / 96 / 192` tile（`192` ≈ 12MP 等效像素）总耗时（ms）与机身温升
  - 非 Root `shell (uid=2000)` `qnn-net-run` 连通性确认
