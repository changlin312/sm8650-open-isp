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

## 2. `qnn-net-run` × `NAFNet-DeNoise (W8A16)` 推理延迟与温升压测（待执行）

- **状态**：`PENDING`（等待获取 `qualcomm/NAFNet-DeNoise` 的 `W8A16` 资产或本地导出等效模型编译为 SM8650 `v75` context binary）
- **待测指标**：
  - 单 `512×512` tile 推理延迟（ms）
  - 连续 24 个 tile（~12MP）总耗时（ms）
  - 峰值内存（RSS）与机身温度变化
  - HTP v75 burst / performance profile 对比
