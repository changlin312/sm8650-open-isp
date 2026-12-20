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

### Phase 0 待核查项
- `/dev/fastrpc-cdsp` 设备节点存在性与权限
- `cdsprpcd` 守护进程运行状态
- `/vendor/lib/rfsa/adsp` 等 cDSP 运行依赖完整性
- `SELinux` 模式与 AVC 拒绝日志
- 是否支持 `CDSP_UNSIGNED_PD`（免签名沙箱保护域）
- HP3 主摄在 `1×` 与 `2.1× ISZ` 模式下的 Camera2 RAW10/16 流能力与实际 CFA 排列

---

## 3. 设备安全红线

- 严禁触碰 3 个已稳定 HDR 模块：`mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo`。
- 严禁触碰底层分区：`boot`、`init_boot`、`vbmeta`、`DTBO`。
- 严禁修改 `/sdcard/DCIM/Camera/` 用户相册与原厂备份镜像。
- 不修改现役 AGC 9.6 配置与 `mz21_cam_unlock` 现有配置。
- 本项目所有真机验证优先走独立 CLI 或独立包名 App。
