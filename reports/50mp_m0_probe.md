# M0 阶段报告 — 魅族 21（SM8650）`8000×6000`（50MP）RAW 门禁探针结论

- **日期**：2026-12-24
- **分支**：`feat/50mp-m0-probe`
- **设备**：魅族 21（SM8650 `pineapple`, ADB `461QYFDQ2247V`, 混血 ColorOS 17 `/system` + 魅族原厂 `/vendor`）
- **依据规划**：[`docs/plan-50mp-mode.md`](plan-50mp-mode.md) §4 M0
- **门禁结论**：**NO-GO（暂停推进 M1–M4，第三方 Camera2 RAW 通道无法获取真 50MP 物理全帧）**

---

## 1. 实测实验矩阵与原始数据

我们在魅族 21 真机上通过 `com.sm8650.openisp` 对 Cam 0（三星 HP3 主摄）的 `MAXIMUM_RESOLUTION`（`8000×6000`）RAW 输出进行了 4 组递进验证，均开启 `CaptureRequest.SENSOR_PIXEL_MODE = SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION`：

| 实验编号 | Session 与格式配置 | Logcat 报告尺寸 & 帧间隔 | 拉回 PC 实测有效像素/字节范围 | 视觉/结构诊断 |
| :---: | :--- | :--- | :--- | :--- |
| **E1** | `DEFAULT` 预览 (`1440×1080`) + `RAW_SENSOR` (`8000×6000`) | `w=8000 h=6000 rowStride=16000`, `4/4` 帧 `dt=[40.0,40.0,40.0] ms`, `dng_bytes=96,053,460` | 总 `48,000,000` u16 (`96 MB`)；**`last_nz = 11,999,999`**（仅前 `24 MB` 非零，行 `1500..5999` 全 `0`） | 前 `1500` 行内将 `4000×3000` 的偶行(G/B)与奇行(R/G)左右并排折叠；`rawpy` 预览呈左右红/蓝双半幅键盘、底部 3/4 全黑 |
| **E2** | E1 + 拍照前 `stopRepeating()` | `w=8000 h=6000`, `dt=[33.2,33.2,33.2] ms` | `nonzero_top_half = 1.0`, **`nonzero_bottom_half = 0.0`** | 与 E1 完全一致，HAL 仍吐 12MP 数据 |
| **E3** | 抓拍前关闭预览，重建**纯 `RAW_SENSOR` (`8000×6000`) 单流 Session** | `OPENISP_50MP_RAW_ONLY_SESSION configured`, `dt=[66.4,33.2,33.2] ms` | `total_u16 = 48,000,000`, **`last_nz = 11,999,999`**（严丝合缝 `4000×3000` 像素） | 彻底排除预览流干扰后，HAL 依然只写入 `12,000,000` 像素 |
| **E4** | 预览 Repeating 也设 `MAXIMUM_RESOLUTION` + `RAW10` (`8000×6000`) | `OPENISP_ZOOM_META crop=[0,0][8000,6000]`, `rowStride=10000` | 总 `60,000,000 B`；**`last_nz = 15,119,959 B`**（`≈ 4032×3000×10/8`），`bottom_half_nz = 0.0` | 切换 `ImageFormat.RAW10` 后同样只填充了 12MP 数据量，后 3/4 buffer 全零 |

---

## 2. 根因判定

1. **硬件静态表上报了能力，但底层 HAL 未真实切换 Sensor 50MP RAW Mode**：
   - 虽然 `dumpsys media.camera` 中 Cam 0 声明了 `ULTRA_HIGH_RESOLUTION_SENSOR` 及 `[32 8000 6000 OUTPUT]` / `[37 8000 6000 OUTPUT]`，但实际运行在魅族 21 + ColorOS 17 混血 HAL（`CamX`）上时，第三方 Camera2 请求 `MAXIMUM_RESOLUTION` 的 RAW 流仅修改了缓冲区分配尺寸（`96 MB` `RAW_SENSOR` / `60 MB` `RAW10`）与 `SCALER_CROP_REGION` 元数据（`[0,0][8000,6000]`），底层 Sensor 仍工作在 `4000×3000` 16-in-1 binning 模式，并将 12MP 帧直接拷贝进 50MP 缓冲的前 1/4（`24,000,000 B` / `15,120,000 B`）。
2. **M0 门禁价值验证**：
   - 在未改动 Stage 3 分条带、未修改引擎 C ABI 和 App UI 之前，仅通过 M0 轻量探针即 100% 实锤了底层 HAL 物理阻塞，避免了后续 M1–M3 无效工程投入，也保护了 `main` 分支现有 12MP 管线的稳定性。

---

## 3. 决策与后续建议

1. **停止 `8000×6000` RAW 模式的 M1–M4 实施**（保留 `docs/plan-50mp-mode.md` 与本报告作为硬件能力实证记录）。
2. **移除 App 中的临时 `probe_50mp` 探针代码**，恢复并确认 `main` 分支的 `12MP` 生产 APK 正常构建安装。
3. **高解析力替代路径（已落地）**：
   - 继续使用本仓库 **Q4 已集成的手持亚像素多帧超分（Handheld MFSR）** + **2.0× ISZ（`PMRID_HP3_ISZ_v1` 硬件传感器中心裁剪）**，二者均基于真物理 12MP RAW 帧运行，无 HAL 兼容性风险。
