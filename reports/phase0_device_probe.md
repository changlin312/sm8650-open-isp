# Phase 0 硬件与混搭系统只读摸底报告

- **日期**：2026-12-21（UTC: `2026-12-20T18:53:16Z`）
- **设备序列号**：`461QYFDQ2247V`（魅族 21 硬件 + 一加 15 ColorOS 17 混搭 ROM）
- **脚本**：[`scripts/phase0_probe/run_probe.ps1`](../scripts/phase0_probe/run_probe.ps1) / [`probe_device.sh`](../scripts/phase0_probe/probe_device.sh) / [`parse_camera_dumpsys.py`](../scripts/phase0_probe/parse_camera_dumpsys.py)
- **操作性质**：**100% 只读**（未向手机写入、推送或修改任何文件）
- **原始日志**：保存在本地 `local_data/outputs/`（已被 `.gitignore` 忽略）

---

## 1. 总体结论（Go / No-Go）

| 子系统 | 结论 | 关键证据 |
| :--- | :--- | :--- |
| **Hexagon cDSP / HTP v75 NPU** | **GO（完全就绪，可进 `qnn-net-run` 首测）** | `32300000.remoteproc-cdsp` 状态 `running`；`cdsprpcd` 运行中；`/dev/adsprpc-smd` 存在；`fastrpc_shell_unsigned_3` 存在；系统预装 `libQnnHtp.so` + `libQnnHtpV75Stub.so` + `libQnnHtpV75Skel.so` |
| **Adreno 750 GPU（OpenCL / Vulkan）** | **GO（完全就绪）** | OpenGL ES 3.2 `V@0762.43`；`/vendor/lib64/hw/vulkan.adreno.so`、`libOpenCL.so`、`libOpenCL_adreno.so`、`libCB.so`、`libgsl.so` 均就位 |
| **Camera2 RAW / HP3 主摄** | **GO（支持 12MP & 48MP RAW）** | Cam 0（主摄 HP3）支持 `RAW_SENSOR` / `RAW10` / `RAW_PRIVATE` `4000×3000` 及 MaxRes `8000×6000`，CFA = **`GBRG`**，10-bit 黑电平 `64` / 白电平 `1023` |
| **权限与 SELinux 提醒** | **需注意（Phase 3 重点验证）** | `SELINUX=Enforcing`；`/dev/adsprpc-smd` 为 `system:system 0664`，`shell (uid=2000)` 仅 `r=yes w=no`。Phase 0 CLI 压测用 `su -c` 无障碍，Phase 3 普通 App 需实测 FastRPC 访问策略 |

---

## 2. 系统与混搭 ROM 核查

- **Kernel**：`Linux localhost 6.1.194-android14-11-花花花 #12 SMP PREEMPT Tue Dec 8 18:39:19 UTC 2026 aarch64`
- **Root / SELinux**：KernelSU `context=u:r:ksu:s0`；`SELINUX=Enforcing`
- **SoC / 平台**：`ro.board.platform=pineapple`，`ro.soc.model=SM8650`，`ro.soc.manufacturer=QTI`，`ro.hardware=qcom`
- **系统版本**：Android `17`（SDK `37`）
- **指纹属性**（端口 ROM 统一覆盖了 `ro.product.vendor.*` 显示为 `PLK110`）：
  - `ro.build.fingerprint=OnePlus/PLK110/OP60FFL1:17/CP2A.260605.016/B.22eb675_320cbb_312fbe:user/release-keys`
  - `ro.vendor.build.fingerprint=OnePlus/PLK110/OP60FFL1:17/CP2A.260605.016/B.22eb675_320cbb_312fbe:user/release-keys`
- **GPU 属性**：`ro.hardware.vulkan=adreno`，`ro.hardware.egl=adreno`
- **已装模块核对**（只读 `ls`）：`mz21_cam_unlock`、`mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo` 等均在位未动。

---

## 3. FastRPC / cDSP / Hexagon HTP v75 核查详情

### 3.1 设备节点与守护进程
- 设备节点（SM8650 QTI Android 内核使用 `adsprpc-smd` 命名，而非 `/dev/fastrpc-cdsp`）：
  - `/dev/adsprpc-smd`：`crw-rw-r-- 1 system system u:object_r:vendor_qdsp_device:s0 475, 0`
  - `/dev/adsprpc-smd-secure`：`crw-r--r-- 1 system system u:object_r:vendor_xdsp_device:s0 475, 1`
- 非 Root `shell (uid=2000)` 权限：`/dev/adsprpc-smd: r=yes w=no`
- 守护进程与内核线程：
  - `cdsprpcd`（`u:r:vendor_cdsprpcd:s0`, `system`, PID `2431`）
  - `adsprpcd`（`u:r:vendor_adsprpcd:s0`, `system`, PID `2428`）
  - `audioadsprpcd`（`u:r:vendor_audioadsprpcd:s0`, `media`, PID `840`）
  - `[cdsprm-wq]`、`[glink_cdsp]`、`[irq/394-glink-native-cdsp]` 均活跃
- Remoteproc 状态：
  - `remoteproc0`: `188101c.remoteproc-spss` = `attached`
  - `remoteproc1`: `3000000.remoteproc-adsp` = `running`
  - `remoteproc2`: `4080000.remoteproc-mss` = `running`
  - `remoteproc3`: **`32300000.remoteproc-cdsp` = `running`**

### 3.2 `CDSP_UNSIGNED_PD` 与预装 QNN/SNPE 运行库
- **`/vendor/dsp/cdsp/fastrpc_shell_unsigned_3` 存在**（1,300,212 字节），表明固件具备免签名保护域（Unsigned PD）运行壳；实际调用能力将在 `qnn-net-run` 首测中确认。
- **`/vendor/dsp/cdsp/fastrpc_shell_3`**（1,303,896 字节）同时存在。
- **预装 ARM64 主机侧库（`/vendor/lib64/`）**：
  - `libcdsprpc.so` / `libadsprpc.so`（467,568 B）
  - `libQnnHtp.so`（1,464,312 B）
  - `libQnnHtpPrepare.so`（22,602,440 B）
  - `libQnnHtpV75Stub.so`（391,000 B）
  - `libQnnSystem.so`（284,680 B）
  - 另含 `libSnpeHtpV75Stub.so`、`libSnpeHtpV75Skel.so`、`libarcsoft_qnnhtp.so`
- **预装 DSP 侧库（`/vendor/lib/rfsa/adsp/`）**：
  - `libQnnHtpV75.so`（8,727,568 B）
  - `libQnnHtpV75Skel.so`（7,753,136 B）
  - `libarc_htp_driver_skel.so`、`libhme_dsp_skel.so`、`libmctfengine_skel.so` 等
- **SELinux AVC 日志**：未见 `cdsprpcd` / `qnn` / `fastrpc` 相关拒绝（仅见 1 条无关的 `com.oplus.lfeh` 访问 `vendor_data_file` 拒绝）。

---

## 4. Adreno 750 GPU 核查详情

- SurfaceFlinger：`GLES: Qualcomm, Adreno (TM) 750, OpenGL ES 3.2 V@0762.43 (GIT@3e46547c6d, I05d4d500aa, 1763454983) (Date:11/18/25)`
- 驱动库（`/vendor/lib64/`）：
  - `hw/vulkan.adreno.so`（3,291,672 B）
  - `libOpenCL.so`（63,632 B）& `libOpenCL_adreno.so`（167,880 B）
  - `libCB.so`（2,893,216 B）& `libgsl.so`（2,276,440 B）
  - `egl/libGLESv2_adreno.so`（4,829,792 B）

---

## 5. Camera2 RAW 与三星 HP3 传感器能力表

由 `dumpsys media.camera`（5 个 HAL 设备）解析：

| Cam ID | Facing | Focal (mm) | Physical Size (mm) | Active Array | CFA | Black Level | White Level | ISO Range (Analog Max) | Physical IDs | Key Caps |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | BACK | 5.78 | 8.98 × 6.74 | `4 4 4000 3000` | **GBRG** | `64 64 64 64` | `1023` | `100 ~ 12800 (12800)` | - | RAW, MANUAL_SENSOR, BURST_CAPTURE, ULTRA_HIGH_RESOLUTION_SENSOR |
| 1 | FRONT | 3.28 | 4.60 × 3.46 | `4 4 3280 2460` | GRBG | `64 64 64 64` | `1023` | `100 ~ 1600 (1600)` | - | RAW, MANUAL_SENSOR, BURST_CAPTURE, ULTRA_HIGH_RESOLUTION_SENSOR |
| 2 | BACK | 1.86 | 2.90 × 2.18 | `0 0 2592 1944` | GBRG | `64 64 64 64` | `1023` | `100 ~ 1600 (1600)` | - | RAW, MANUAL_SENSOR, BURST_CAPTURE |
| 3 | BACK | 2.10 | 4.71 × 3.49 | `0 0 4208 3120` | GBRG | `64 64 64 64` | `1023` | `100 ~ 1600 (1600)` | - | RAW, MANUAL_SENSOR, BURST_CAPTURE |
| 4 | BACK | 5.78 | 8.98 × 6.74 | `4 4 4000 3000` | **GBRG** | `64 64 64 64` | `1023` | `100 ~ 12800 (12800)` | `3 0 2` | RAW, MANUAL_SENSOR, BURST_CAPTURE, LOGICAL_MULTI_CAMERA |

### RAW 流配置细节
- **Cam 0（HP3 主摄，orient=90，zoom `1.0 ~ 8.0`，maxStreams `[RAW=1, YUV=3, STALL=2]`，binning `2×2`）**：
  - Standard：`RAW10` / `RAW_PRIVATE` / `RAW_SENSOR` **`4000×3000`**
  - MaxRes：`RAW10` / `RAW_PRIVATE` / `RAW_SENSOR` **`8000×6000`**（`activeArrayMaxRes = 16 16 8000 6000`，`pixelArraySizeMaxRes = 8032×6032`）
  - `opaqueRawSizeMaximumResolution` 报告含 `16000×12000`（200MP 原生）与 `8000×6000`
- **Cam 4（后置逻辑多摄，zoom `0.7 ~ 10.0`，包含物理 ID `3, 0, 2`）**：
  - Standard：`RAW10` / `RAW_PRIVATE` / `RAW_SENSOR` `4000×3000`

> **关键发现（工程坑 4 预警）**：魅族 21 HP3 主摄在 Camera2 静态元数据中的 CFA 排列为 **`GBRG`**（并非默认假设的 `RGGB`），后续无论是 PC 离线 Blind Test 还是端侧 Tile 切块/打包 4 通道模型输入，都必须在 `1×` 与 `2.1× ISZ` 实拍 DNG 中再二次核实实际 `CFAPattern`！

---

## 6. 下一步行动（M1 第 2 步：`qnn-net-run` HTP v75 首测）

1. 在 PC 安装 **Qualcomm AI Engine Direct (QAIRT / QNN) SDK**（含 `aarch64-android` + `hexagon-v75` 库与 `qnn-net-run`），并记录 SDK 版本至 `manifests/`。
2. 下载现成 **`qualcomm/NAFNet-DeNoise`（W8A16）** 到 `local_data/checkpoints/`。
3. 编写 `scripts/qnn_bench/` 脚本，仅推送测试资产到手机隔离目录 `/data/local/tmp/sm8650_open_isp/`，通过 `su -c` 执行 `qnn-net-run`：
   - 验证 Unsigned PD 是否实际可用；
   - 测量单 `512×512` tile 延迟（ms）、连续 24-tile（~12MP）总耗时、峰值内存与温升；
   - **注意**：系统 `/vendor/lib64/` 预装 QNN 库可能与新下载 QAIRT SDK 主版本不一致，首测优先使用 SDK 自带配套的 `libQnnHtp.so` + `libQnnHtpV75Stub.so` + `libQnnHtpV75Skel.so` 放于隔离目录并设置 `LD_LIBRARY_PATH` / `ADSP_LIBRARY_PATH`，避免版本错配！
