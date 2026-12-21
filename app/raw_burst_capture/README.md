# SM8650 RawBurst (`com.sm8650.rawburst`)

专为 Phase 1 离线盲测打造的**极简独立包名、零处理 Camera2 多帧 RAW 连拍采集 App**。

## 为什么不用 OpenCamera / AGC 直接抓连拍？
- OpenCamera 不锁定多帧连拍的每帧曝光/ISO/对焦，且常跳过禁用 ZSL 或混用 `NOISE_REDUCTION`/`EDGE`。
- AGC 9.6 内部已做自研合并/降噪/锐化，无法拿到干净统一的未加工原始连拍帧序列和完整 `burst_meta.json`。

## 核心保障
- **独立包名 & 隔离存储**：`com.sm8650.rawburst`，文件仅保存在 `/sdcard/Android/data/com.sm8650.rawburst/files/bursts/`，**绝不触碰 `/sdcard/DCIM/Camera/` 或现有相机配置**。
- **逐帧时间戳精确配对**：使用 `SENSOR_TIMESTAMP` 严格配对 `Image` 与 `TotalCaptureResult` 后再写入 `DngCreator`，避免多帧元数据错位。
- **严格关闭一切 HAL 后处理与 ZSL**：
  - `CONTROL_AE_MODE = OFF`（锁死曝光与 ISO）
  - `CONTROL_AWB_LOCK = true`
  - `CONTROL_AF_MODE = OFF`（锁定对焦距离）
  - `CONTROL_ENABLE_ZSL = false`
  - `NOISE_REDUCTION_MODE = OFF`、`EDGE_MODE = OFF`、`HOT_PIXEL_MODE = OFF`、`COLOR_CORRECTION_ABERRATION_MODE = OFF`
  - `STATISTICS_LENS_SHADING_MAP_MODE = ON`
- **完整元数据**：每组连拍同步输出 `burst_meta.json`（逐帧时间戳、曝光、ISO、动态黑电平、噪声配置、AWB 增益、LSC 尺寸、静态 CFA）。

## 构建与安装（零 Gradle / 零联网依赖）
```powershell
powershell -ExecutionPolicy Bypass -File app\raw_burst_capture\build_and_install.ps1 -Install
```
所有构建产物（`.apk` / `.dex` / `.class` / `debug.keystore`）均位于已被 `.gitignore` 忽略的 `local_data/outputs/raw_burst_build/`。

## `v0.2.0` 一键 ELD 噪声标定模式
- **`DARK SWEEP`**：遮严镜头（全黑）一键连拍 7 档 ISO（`100, 400, 800, 1600, 3200, 6400, 12800`）× 8 帧（固定 `1/30s`），用于标定黑电平 FPN、行条纹噪声 $\sigma_{\text{row}}$、读出噪声 $\sigma_r$ 与 Tukey-Lambda 分布。
- **`PTC SWEEP`**：对准均匀白墙/屏幕（失焦）一键连拍 6 档 ISO（`100, 400, 800, 1600, 3200, 6400`）× 4 帧（自动按 `baseEV/ISO` 缩放快门防过曝），用于光子转移曲线拟合系统增益 $K(\text{ISO})$。
- 场景标签新增 `gt100`：用于拍摄日光/高照度 `ISO 100` 干净多帧底片供 RTX 3060 轻量微调。

## 命令行自动触发示例（用于联调验证）
```powershell
adb shell am start -n com.sm8650.rawburst/.MainActivity --es auto_capture true --ef zoom 2.1 --ei frames 4 --es scene smoke
```
