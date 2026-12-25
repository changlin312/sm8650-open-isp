# P1 验证报告：前置同色 8 邻域 DPC 坏点剔除 + Auto-ETTR 自适应 + 超广角暗光 10–12 帧

- **前序分支**：`feat/iq-p0-spatial-neff-snr-blend`（`b7efc52`）
- **开发分支**：`feat/iq-p1-dpc-ettr-uw`
- **日期**：`2026-12-25`
- **状态**：主机 19/19 单测 PASS · Android `arm64-v8a` 编译通过

---

## 1. 改动摘要

1. **前置同色 8 邻域 DPC 坏点剔除**（[`engine/gpu/hdrplus_kernels.cl.h`](../engine/gpu/hdrplus_kernels.cl.h)、[`engine/gpu/hdrplus_opencl.h`](../engine/gpu/hdrplus_opencl.h)、[`engine/gpu/hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp)）：
   - 针对 `HOT_PIXEL_MODE_OFF` 下的原始传感器孤立亮点/死点，在 Stage-1 OpenCL `pack_u16_4ch_and_luma` / `pack_4ch_and_luma` 与 CPU 参考路径 `merge_cpu` 中，对每个 Bayer 像素读取同色 8 邻域（±2 步长 N/S/W/E/NW/NE/SW/SE），计算极值 `mn8`/`mx8` 与十字中值 `med4`。
   - 当且仅当 `c > mx8 + thr` 或 `c < mn8 - thr`（`thr = max(0.05, 0.85*(mx8 - mn8) + 0.15*med4)`）时替换为 `med4`，在对齐前零额外内存拷贝完成坏点剔除，同时保护 1px 边缘、角点、2D 宽带高频纹理与 Nyquist 棋盘格。
   - 通过 `HdrPlusConfig::enable_dpc`（默认 `true`）控制。
2. **Auto-ETTR 亮暗自适应升级**（[`Camera2Controller.java`](../app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)）：
   - 零额外图像拷贝：直接由实时预览 `TotalCaptureResult` 的 `ISO`、`expNs`、`LENS_APERTURE` 计算场景照度代理 $\text{EV}_{100} = \log_2(N^2 / (t \cdot \text{ISO}/100))$，结合 `CONTROL_AE_STATE` 判断高光削顶风险：
     - 低 ISO 强逆光/高亮度（`ISO <= 160` 且 `EV_100 >= 10.5`）：欠曝幅度平滑放宽至 **`-1.25 ~ -1.50 EV`**（`plannedEttrGain` 上限同步放宽至 `3.5×`）。
     - 中等日光（`ISO <= 250`）：维持 `-1.25 EV`；室内/黄昏（`250..800`）：平滑收敛至 `-0.30 EV`。
     - 高 ISO 夜景（`800..1200`）：及时回正至 **`-0.30 ~ 0.00 EV`**，`ISO >= 1200` 或 `FLASH_REQUIRED` 直接回正 `0.00 EV`，避免暗光强行欠曝放大底噪。
3. **`0.7×` 超广角极暗光 `10–12` 帧自适应分支**（[`MainActivity.java`](../app/openisp/src/com/sm8650/openisp/ui/MainActivity.java)）：
   - 主摄（Cam 0）严格保持 `4 / 6 / 8` 帧甜点基线不变。
   - `0.7×` 超广角（Cam 3）在自动帧数模式下：`ISO <= 250` 取 4 帧、`250..800` 取 6 帧、**`800..1200` 取 10 帧、`ISO >= 1200` 取 12 帧**。
   - 内存与缓冲安全核验：`rawReader maxImages = 14 >= 12`、`MAX_POOLED_RAW_BUFS = 16 >= 12`、OpenCL `ensure_buffers` 按 `n_frames` 动态扩容 `d_alt_stack_`（12 帧 `4208×3120` 约 `583 MB`，安全运行于 SM8650 12/16 GB 内存）。

---

## 2. 单元测试与构建验证

| 测试项 | 结果 | 说明 |
| :--- | :---: | :--- |
| `TEST 19a` 孤立热点 (`0.98`) / 死点 (`0.00`) 剔除 | **`hot_err = 0.00e+00`, `dead_err = 0.00e+00`** | 100% 精准剔除 |
| `TEST 19b` 高频纹理保护（2px 竖线 + 45° 斜边 + 2D Nyquist 棋盘格） | **`HF texture max_diff = 0.00e+00`** | 零误伤高频纹理 |
| `TEST 16` 宽带 2D 高频亚像素 MFSR 回归 | **`42.92 dB → 43.06 dB (+0.13 dB)`** | 无副作用回归 |
| 全部主机单测（`TEST 1–19`） | **19/19 PASS** | 零回归 |
| Android `arm64-v8a` 交叉编译 | **PASS** | `libmyrawpipe.so` / `raw_pipe_cli` 零错误 |
