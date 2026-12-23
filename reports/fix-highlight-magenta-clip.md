# 强高光发紫/洋红偏色排查与修复报告（`v0.8.3-highlight-magenta-fix`）

- **日期**：2026-12-23
- **分支**：`fix/highlight-magenta-clip`（基于 `main` / `11f7ebe` / `v0.8.2-isz-fcs-orient`）
- **验证状态**：宿主机 `TEST 1`–`TEST 13c` 全量通过；Android `arm64-v8a` APK (`12.19 MB`) 已构建并推送至 `/sdcard/Download/sm8650-openisp.apk`

---

## 1. 现象与实拍证据

用户实拍反馈：外拍明亮天空、地面反光与地铁灯箱最高光区域出现明显紫色/洋红色调。

只读拉取手机 `/sdcard/DCIM/SM8650OpenISP/` 当日样张至 `local_data/debug_magenta/`（不入库）后统计：

| 文件 | 亮部占比 (`max > 0.70`) | 洋红占比 (`R,B > G+0.04`) | 强洋红占比 (`R,B > G+0.10`) | 典型 RGB 均值 |
| :--- | :---: | :---: | :---: | :---: |
| `OPENISP_20261223_154452_1.0x_HDR.jpg` | 24.23% | 17.236% | 7.057% | `(0.82, 0.67, 0.80)` |
| `OPENISP_20261223_154507_1.0x_HDR.jpg` | 37.92% | 33.605% | 23.413% | `(0.85, 0.67, 0.83)` |
| `OPENISP_20261223_154612_1.0x_HDR.jpg` | 23.22% | 18.429% | 10.731% | `(0.87, 0.72, 0.86)` |
| `OPENISP_20261223_154623_2.0x_HDR.jpg` | 23.80% | 13.161% | 0.616% | `(0.84, 0.78, 0.85)` |
| `OPENISP_20261223_163210_2.0x_HDR.jpg` | 9.99% | 3.705% | 2.532% | `(1.00, 0.86, 1.00)` |

同时解析当日 DNG SubIFD 线性 16-bit Bayer 数据，直接观测到 **Stage 2 输出上限被硬截断** 的证据：

- `OPENISP_20261223_172955_2.0x_HDR.dng`：`Gb / R / B` 最大值全部卡在 **`60488`**（`0.9230 × 65535`，而非 `65535`）；
- `OPENISP_20261223_173024_1.0x_HDR.dng`：`Gb / R / B` 最大值全部卡在 **`63868`**（`0.9746 × 65535`）。

---

## 2. 根因分析

### 根因 1（主因）：Stage 2 低 ISO K-Sigma 映射击穿 `uFxp_16` 量化上限

QNN W8A16 context binary 输入张量 `uFxp_16`（`scale=0.05798729, offset=-16`）在 `x_k` 域的上限为 `3799.27`，输出张量（`scale=0.058124, offset=-20`）上限为 `3807.99`。

在低 ISO + 高有效帧数（`N_eff ≈ 6.5`）下，`compute_ksigma_affine()` 计算出的 `cvt_k` 与正偏置 `cvt_b` 均极大，导致线性 `[0, 1]` 内中高亮度像素被大面积截断在 `65535`：

| 档位 (`N_eff = 6.5`) | `cvt_k` | `cvt_b` | `uFxp_16` 线性截断上限 `clip_high` |
| :--- | :---: | :---: | :---: |
| `1.0x @ ISO 50` | 233.89 | +31014.96 | `-0.0748`（整帧截断） |
| `1.0x @ ISO 100` | 109.89 | +6844.84 | **`0.0701`**（93% 截断） |
| `1.0x @ ISO 200` | 53.33 | +1611.49 | `0.2468` |
| `1.0x @ ISO 400` | 26.28 | +390.43 | `0.5492` |
| `1.0x @ ISO 1600` | 6.50 | +22.77 | `2.2796`（无截断） |
| `2.0x ISZ @ ISO 100` | 66.84 | +2609.19 | **`0.1813`**（82% 截断） |
| `2.0x ISZ @ ISO 160` | 31.86 | +592.81 | `0.4464` |
| `2.0x ISZ @ ISO 400` | 10.30 | +61.80 | `1.4345`（无截断） |

由于中性物体在原始 Bayer 域中 `G` 比 `R / B` 高 `1.7~2.0×`，`G` 率先越过 `clip_high` 并被 NPU 压低；随后 `finalize_and_blend_bayer()` 以默认 `alpha_highlight = 0.15` 做混合（`0.85 × GPU_Merged + 0.15 × NPU_Clipped`），导致：
1. 未过曝的明亮天空、人行道地砖、反光区域中 `G` 被压低幅度远大于 `R / B`，经 WB 增益后直接发紫；
2. 传感器已饱和的灯箱高光（`G = 1.0`）被拉低至 `~0.86–0.92`，绕过 Stage 3 `smoothstep(0.92f, 0.995f, ...)` 紫边防护。

### 根因 2（次因）：Stage 3 紫边防护未区分预 LSC 饱和与边角 LSC 增益放大

`hdr_iso21496.cpp` 原先在无钳位 LSC 之后用 `gw * inv_wb_g` 触发 `smoothstep(0.92f, 0.995f, ...)`，当边角 LSC 增益 `> 1.0`（如 `1.8×`）时，会将未在传感器端饱和的暖色/蓝色边角高光误判为饱和并压平色度。

### 补充排查结论
- `rcd_demosaic.cpp` Pass 6 FCS 在平坦中性高亮上 `Cb = Cr = 0`，不引入大面积洋红；
- `DYNAMIC_CCT` 已逐行归一化（行和为 `1.0`），保持中性灰不变。

---

## 3. 修复方案

1. **Stage 2 量化上限回退**（`engine/core/bayer_tiler.{h,cpp}`、`engine/api/raw_pipe_api.cpp`）：
   - 新增 `compute_ksigma_safe_range()`，按输入/输出 `uFxp_16` 上限的 `[0.78, 0.94]` 换算回线性 `[0, 1]` 安全衰减区间 `[ramp_start, ramp_end]`；
   - 在 `finalize_and_blend_bayer()` 与 `residual_blend_bayer()` 中按 **2×2 Bayer quad 最大值 `q_max`** 统一执行 C1 平滑衰减至 `alpha = 0.0f`（四通道同权重，零色偏）；
   - 当 `ramp_end <= 0.0f`（如 ISO 50）时直接旁路 Stage 2 NPU，输出纯净 Stage 1 合并结果；
   - `BURST_DONE` 日志新增 `ks_safe=[%.3f,%.3f]` 遥测字段。
2. **Stage 3 预 LSC 紫边防护**（`engine/develop/hdr_iso21496.cpp`）：
   - 在 Stage 3A（`develop_linear_display_p3_f32`）和 Stage 3B（`develop_stage3_hncs_hdr` Pass 1 / Pass 2）中改用 `g_pre_lsc = gw * inv_wb_g / g_lsc` 驱动 `smoothstep(0.92f, 0.995f, g_pre_lsc)`。
3. **回归单测**（`engine/tests/test_core_cpu.cpp`）：
   - 新增 `TEST 13a / 13b / 13c`，覆盖低 ISO `uFxp_16` 截断复现与修复、ISO 50 直通以及 Stage 3 预 LSC 保护。

---

## 4. 验证结果

- **宿主机单元测试**（`MinGW g++ -std=c++17 -O2 -Wall -Wextra`，`TEST 1`–`TEST 13c` 全通过）：
  - `1.0x_ISO100`：`safe=[0.040,0.062]` | 旧路径 `old_sky=(0.531,0.521,0.528) old_lb=(0.871,0.861,0.868)` → 新路径 `new_sky=(0.600,0.600,0.600) new_lb=(1.000,1.000,1.000)`
  - `2.0xISZ_ISO160`：`safe=[0.344,0.418]` | 旧路径 `old_lb=(0.984,0.917,0.962)` → 新路径 `new_lb=(1.000,1.000,1.000)`
  - `1.0x_ISO400`：`safe=[0.425,0.515]` | 旧路径 `old_lb=(1.000,0.932,0.987)` → 新路径 `new_lb=(1.000,1.000,1.000)`
  - `1.0x_ISO1600`：`safe=[1.777,2.143]`（夜景不触发，零回退）
  - `ISO50`：`safe=[-0.0888,-0.0786]`, `max_diff=0.00e+00`
  - `Stage3 pre-LSC guard`：未饱和边角 `unsat_R/G=1.428`，传感器饱和绿高光 `sat_lin_chroma=2.38e-07`, `sat_s3b_RGB=(246,246,246) chroma=0`
- **Android 构建与推送**：
  - `app/openisp/build_and_install.ps1 -PushToDownload` 构建成功（`12.19 MB`），已推送至 `/sdcard/Download/sm8650-openisp.apk`。
