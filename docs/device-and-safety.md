# 魅族 21 设备现状、混搭 ROM 约束与安全红线

> 来源摘要自 [00-handover-baseline.md](00-handover-baseline.md)。任何真机测试结果请追加到 `reports/` 并在本页同步已确认事实。

---

## 1. 硬件规格

- **机型**：魅族 21（`M2461`）
- **SoC**：高通骁龙 8 Gen 3（`SM8650` / `pineapple`）
  - **GPU**：Adreno 750（Vulkan Compute / OpenCL）
  - **NPU / DSP**：Hexagon **v75**（标量核 + **HVX** 1024-bit 向量 DSP + **HMX / HTP** 矩阵张量引擎，支持 `INT8` / `W8A16` / `FP16`）
- **主摄传感器**：200MP 三星 HP3
- **现役底层相机模块**：`/data/adb/modules/mz21_cam_unlock/`（`v0.2.5-proto`，3 条单文件只读 bind-mount），主摄 `1× / 2.0× / 2.1× ISZ / 5×` 已调通且视场 1:1 居中。

---

## 2. 混搭系统环境（关键约束）

| 层级 | 当前状态 |
| :--- | :--- |
| `/system` | 一加 15（`PLK110`）ColorOS 17 移植包 |
| `/vendor` | 魅族 21 原厂 `/vendor`（含魅族 CamX HAL、cDSP 固件、FastRPC 驱动 `cdsprpcd`） |
| Kernel / Root | Kernel `6.1.194`，KernelSU `v3.3.1`（`su -c` 可用） |

### Phase 0 核查结果（详见 [phase0_device_probe.md](../reports/phase0_device_probe.md)）
- [x] FastRPC 节点：`/dev/adsprpc-smd`（`system:system 0664`, `u:object_r:vendor_qdsp_device:s0`）与 `/dev/adsprpc-smd-secure`；非 Root `shell` 仅 `r=yes w=no`（注：SM8650 Android 内核无 `/dev/fastrpc-cdsp` 别名）
- [x] 守护进程与 cDSP：`cdsprpcd`（PID 2431）运行中，`32300000.remoteproc-cdsp` 状态 `running`
- [x] 运行库与依赖：`/vendor/lib64/libcdsprpc.so`、`libQnnHtp.so`、`libQnnHtpV75Stub.so` 及 `/vendor/lib/rfsa/adsp/libQnnHtpV75.so`、`libQnnHtpV75Skel.so` 完整就位
- [x] `SELinux` 模式：`Enforcing`；未见 `cdsprpcd` / `qnn` / `fastrpc` AVC 拒绝（Phase 3 普通 App 需再实测访问策略）
- [x] `CDSP_UNSIGNED_PD` 壳与真实调用：`/vendor/dsp/cdsp/fastrpc_shell_unsigned_3` 存在，且 **`qnn-platform-validator`（QAIRT `2.53.0`）已在 Root 与非 Root `shell (uid=2000)` 双双通过 DSP 单元测试**（详见 [phase0_htp_benchmark.md](../reports/phase0_htp_benchmark.md)）
- [x] Adreno 750 GPU：GLES 3.2 `V@0762.43`，`vulkan.adreno.so`、`libOpenCL.so` / `libOpenCL_adreno.so` 就位，且 **`qnn-platform-validator --backend gpu --testBackend` 通过**
- [x] HP3 主摄（Cam 0）Camera2 RAW：`RAW_SENSOR`/`RAW10`/`RAW_PRIVATE` `4000×3000` 及 MaxRes `8000×6000`，静态 CFA = **`GBRG`**，10-bit 黑电平 `64` / 白电平 `1023`（`2.1× ISZ` 实拍 DNG CFA 待 Phase 1 二次校验）

---

## 3. 设备安全红线

- 严禁触碰 3 个已稳定 HDR 模块：`mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo`。
- 严禁触碰底层分区：`boot`、`init_boot`、`vbmeta`、`DTBO`。
- 严禁修改 `/sdcard/DCIM/Camera/` 用户相册与原厂备份镜像。
- 不修改现役 AGC 9.6 配置与 `mz21_cam_unlock` 现有配置。
- 本项目所有真机验证优先走独立 CLI 或独立包名 App。
