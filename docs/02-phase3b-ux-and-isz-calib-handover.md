# Phase 3B+ 交接文档 — `2.0x ISZ` ELD 噪声标定与双表 K-Sigma 接入

> **交接基线**：`v0.7.1-phase3b-ux`（2026-12-23，local `main` **`dc657b3`**，领先 `origin/main` 6 个提交）  
> **说明**：本文档面向新对话启动 **`2.0x ISZ` 噪声标定与双表 K-Sigma 切换**；不覆盖历史基线原稿 [`docs/00-handover-baseline.md`](00-handover-baseline.md) 与 Phase 3 架构稿 [`docs/01-phase3-handover.md`](01-phase3-handover.md)。

---

## 1. 新对话开场必读（4 个文件）

1. [`AGENTS.md`](../AGENTS.md) — 设备安全红线、GBRG/W8A16/零生成式规范与仓库治理
2. [`docs/data-contract.md`](data-contract.md) — `FROZEN v1.0` 数据契约
3. [`docs/02-phase3b-ux-and-isz-calib-handover.md`](02-phase3b-ux-and-isz-calib-handover.md) — 本文档
4. [`manifests/hp3_eld_noise_profile_1.0x.json`](../manifests/hp3_eld_noise_profile_1.0x.json) — 现役 `1.0x` ELD 噪声参数基线

---

## 2. 当前基线快照（`v0.7.1-phase3b-ux`）

### 里程碑演进

| Tag | 提交 | 核心交付 |
| :--- | :--- | :--- |
| `v0.5.0` | `76ab70a` | Phase 2D：常驻 Adreno 750 OpenCL HDR+ + 2-Slot `ION_ZERO_COPY` HTP v75（12MP 8f E2E `~1.34–1.56 s`） |
| `v0.6.0-phase3a` | `01c93d3` | Phase 3A：C ABI (`raw_pipe_api.{h,cpp}`)、`uint16` 直传 OpenCL 核、`write_bayer_dng_like_mem()`、独立 App `com.sm8650.openisp` |
| `v0.7.0-phase3b` | `093e3d1` | Phase 3B：HNCS Display P3 影调 + ISO 21496-1 Gain Map HDR、3 级 CCM（`DYNAMIC_CCT` + `DNG_CM1_CM2_BRADFORD`）、Stage 3A 纯线性数字底片 `develop_linear_display_p3_f32()` |
| **`v0.7.1-phase3b-ux`** | **`dc657b3`** | **Phase 3B+**：无拉伸 30fps SDR 预览、`1.0x / 2.0x ISZ / 5.0x` + 对数滑条 + 双指缩放、点按对焦测光框、左下角缩略图跳相册、独立锁定 `ISO/S/EV/全部AUTO`、默认 `RAW:OFF`、白底橄榄绿徕卡自适应图标 |

### 真机、工具链与构建约束

| 项目 | 已核验状态 |
| :--- | :--- |
| 真机 / ROM | 魅族 21（`M2461` / SM8650 `pineapple`, ADB `461QYFDQ2247V`），混血 ROM `/system` ColorOS 17 `PLK110`（Android 16/17）+ `/vendor` 魅族 21 原厂 |
| 主摄传感器 | 三星 HP3（Cam 0，`4000×3000`，`1.0x` & `2.x ISZ` 均为 **`GBRG`**，10-bit `WhiteLevel=1023`, `BlackLevel≈64`, `ISO 100–12800`） |
| 关键工具链（不在 Git） | NDK `27.2.12479018` · CMake `3.31.6` · SDK `C:\ANDROID\Sdk` (`android-36`, `build-tools/36.1.0`) · JDK 17 `C:\ANDROID\jdk-17` · QAIRT `2.53.0.261127` |
| 主机 C++ 单测 | `C:\msys64\ucrt64\bin\g++.exe -std=c++17 -O2 -Wall -Wextra`（MSVC `cl.exe` 不兼容 `<dirent.h>` / `-Wextra`） |
| Python 环境 | `C:\Users\17996\anaconda3\envs\sm8650-research\python.exe`（**必须设置 `$env:PYTHONNOUSERSITE = "1"`**；避免直接用 `conda run`） |
| APK 构建与安装 | `.\app\openisp\build_and_install.ps1 -PushToDownload` → 推送至 `/sdcard/Download/sm8650-openisp.apk`（ColorOS `OplusPackageInstallInterceptManager` 会拦截无界面的 `adb install`，需用户在文件管理手动点击安装） |
| 现役模型 | `local_data/qnn_binaries/pmrid_hp3_eld_v1_w8a16_v75.bin`（`1.76 MiB`, `[1,4,256,256]` NCHW `uFxp_16`, `anchor_iso=1600`） |
| `engine/` 状态 | `v0.7.1-phase3b-ux` 未修改 `engine/` 与 `app/openisp/jni/`，与 `v0.7.0-phase3b` 完全一致 |

### 必须牢记的工程坑

- **Ultra HDR JPEG EXIF**：严禁对含 Gain Map 的 JPEG 调用 `ExifInterface.saveAttributes()`（会重写 APP1 并破坏 MPF 偏移）。
- **静态 ColorMatrix 占位问题**：魅族 21 HAL 静态 `ForwardMatrix1/2` 与 `CM1/CM2` 退化，真实 CCM 来自逐帧 `CaptureResult.COLOR_CORRECTION_TRANSFORM`（`src=BURST_CCT`, `ccm=DYNAMIC_CCT`）。
- **CFA 枚举映射**：Android `SENSOR_INFO_COLOR_FILTER_ARRANGEMENT`（`GBRG=2`）≠ 引擎 `cfa_id`（`GBRG=0`）。
- **双倍 EV 防护**：`AE_MODE_ON` 预览下 `lastPreviewResult` 的 ISO/快门已包含 `AE_EXPOSURE_COMPENSATION`，连拍锁定时严禁再乘 `2^ev`。
- **PowerShell 截图**：PS 5.1 下 `adb exec-out screencap -p > file` 会损坏 PNG；改用 `screencap -p /data/local/tmp/x.png` + `adb pull` + `rm`。
- **Hardware AE Priority**：实测魅族 21 Cam 0 上报 `OPENISP_AE_PRIORITY supported=[0]`，不支持硬件 ISO/快门优先，由 `Camera2Controller` 软件优先逻辑接管。
- **跨平台换行**：仓库内所有源码/脚本/文档强制 `LF`（`CRLF=0`）。

---

## 3. 已结案的预览架构结论（勿重复踩坑）

在 `v0.7.1-phase3b-ux` 开发期间，我们对魅族 21 实测了 3 套非标准预览方案，结论全部留档如下，**后续对话不要重复尝试**：

1. **`HDR-GL-HLG10`（GLES 3.2 `HLG10 -> Display P3` + `COLOR_MODE_HDR`）**：能成功跑通并与 `RAW_SENSOR` 并发（`currentBufferRatio=3.48`），但高通 ISP 的 `HLG10` 流本身已套过鲜艳调色/高反差，叠加着色器与窗口 HLG OOTF 提亮后，**过亮、过艳、对比度过高**，与成片差距大。
2. **路线 A（`SDR-P3` + `TONEMAP_MODE_CONTRAST_CURVE` 64 点注入）**：
   - `SDR-P3` + `RAW_SENSOR` 被魅族 HAL 拒绝（`Session configure failed for mode=SDR-P3`）；
   - `TONEMAP_MODE_CONTRAST_CURVE` 被 CamX HAL 接受，但关闭了内部 ADRC/LTM，导致室内预览凭空暗 **1.5–2 档**，不可用。
3. **路线 B（`PV:RAW` 1/4 下采样直解 RAW + `ANativeWindow` Display P3 / FP16 scRGB）**：
   - 色彩确实与成片高度还原，但 CPU 1/4 解算初版 `10.9 fps / 45 ms`，后续优化至 6 线程缓存分块 + LUT + `FP16 scRGB` 后仍有**机身发热、帧率不稳、HDR 显示偏暗**，不适合日用。
4. **最终定案**：回到**纯净低功耗 30fps `SDR` 广色域预览**（`SurfaceHolder.setFixedSize(1440, 1080)` 彻底修复拉伸，`COLOR_MODE_WIDE_COLOR_GAMUT`，`desiredHdrHeadroom=1.0f`）；最终拍照成片仍完整输出 Display P3 + ISO 21496-1 Ultra HDR Gain Map JPEG。

---

## 4. 下一步主任务：`2.0x ISZ` ELD 噪声标定与双表 K-Sigma 切换

### 为什么优先做双表 K-Sigma，而不是立刻重训 NPU 模型？

- **物理原因**：三星 HP3 主摄在 `1.0x` 下使用 `16-in-1`（`4×4` binning，等效 `2.24 μm`）；切到 **`2.0x ISZ`** 后切为 `4-in-1`（`2×2` binning，等效 `1.12 μm`，单像素进光面积降至 **1/4**）+ 硬件 Remosaic。相同标称 ISO 下，真实系统增益 `K_ISZ(ISO)` 与读出噪声 `σ_read_ISZ(ISO)` 显著高于 `1.0x`。
- **当前问题**：引擎目前无论 `1.0x` 还是 `2.0x ISZ`，都把 `manifests/hp3_eld_noise_profile_1.0x.json` 传给 `compute_ksigma_affine()`，系统性低估了 `2.0x ISZ` 噪声方差，导致 `PMRID_HP3_ELD v1` 降噪力度偏轻。
- **工程最优解**：K-Sigma 仿射变换的本质就是把任意 `(K, σ_read)` 映射至模型固定的 `anchor_iso = 1600` 域。**先标定 `manifests/hp3_eld_noise_profile_2.0x.json` 并在 `zoom >= 1.99f` 时自动切换噪声表**，零额外 NPU 权重、零重训成本，预计解决 **80–90%** 的 `2.0x ISZ` 噪声差距。

### 步骤 1：复用 `com.sm8650.rawburst` 采集 `2.0x ISZ` 暗场 + PTC 数据

工具已现成存在于仓库中，直接复用：
- 采集 App：[`app/raw_burst_capture/`](../app/raw_burst_capture/README.md)（`ZOOM_OPTIONS` 已含 `2.0f`，`DARK SWEEP` 为 `ISO 100/400/800/1600/3200/6400/12800 × 8f @ 1/30s`，`PTC SWEEP` 为 `ISO 100/400/800/1600/3200/6400 × 4f`）。
- 如尚未安装或需重推：`powershell -ExecutionPolicy Bypass -File app\raw_burst_capture\build_and_install.ps1`（ColorOS 下如遇 `adb install` 卡住，推送到 `/sdcard/Download/` 安装）。
- **先核验一件事**：在 `2.0x` 下先抓 1 组 smoke burst 并核实：
  - HAL 上报 `zoomRatio ≈ 1.0` + 全画幅 `scalerCrop`（确认确实触发 HP3 原生 `2.0x ISZ` 而非数码裁切；若需要 `2.1x` 才触发，请明确记录差异并在 `Camera2Controller` 与 `calibrate_hp3_eld.py` 中统一阈值）。
- **正式采集**（全程关闭 HAL NR/Edge/HotPixel/ZSL）：
  1. **`DARK SWEEP @ 2.0x`**（遮严镜头、全黑环境，检查零漏光；目录命名 `calib_dark_iso*_cam0_2.0x_*`）。
  2. **`PTC SWEEP @ 2.0x`**（对准均匀白墙/柔光屏并失焦，建议拍 **2 轮** 以提高 `K(ISO)` 拟合置信度；目录命名 `calib_ptc_iso*_cam0_2.0x_*`）。
- 拉取与完整性校验：使用 [`scripts/data_capture/pull_and_verify_burst.ps1`](../scripts/data_capture/pull_and_verify_burst.ps1)（数据落在 gitignored 的 `local_data/raw_datasets/`）。

### 步骤 2：运行标定脚本生成 `2.0x ISZ` 噪声表与诊断图

[`research/src/eld/calibrate_hp3_eld.py`](../research/src/eld/calibrate_hp3_eld.py) 原生支持 `--zoom` 参数（会按 `calib_dark_iso*_cam*_<zoom>x_*` 和 `calib_ptc_iso*_cam*_<zoom>x_*` 自动匹配并输出）：

```powershell
$env:PYTHONNOUSERSITE = "1"
& "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe" `
  research\src\eld\calibrate_hp3_eld.py `
  --raw-dir local_data\raw_datasets `
  --zoom 2.0
```

产出：
- `manifests/hp3_eld_noise_profile_2.0x.json`
- `reports/phase1_eld_calibration_2.0x.png`

核验指标：
- 确认 `k_linear_dn.r2 >= 0.999`，对比 `2.0x` vs `1.0x` 的 `k_slope`、`sigma_pre_e`、`sigma_post_dn`、`sigma_row`、`tukey_lambda` 与 `black_level_dn_mean` 倍率关系是否符合物理预期（`4-in-1` vs `16-in-1`）。
- 若存在轻度漏光暗场，用 `--exclude-pattern` 剔除后重跑。

### 步骤 3：接入双表 K-Sigma 动态切换（最小侵入改动）

切出分支 `feat/isz2x-eld-noise-profile`，按以下清单接入：
1. [`engine/api/raw_pipe_api.h`](../engine/api/raw_pipe_api.h) & `engine/api/raw_pipe_api.cpp`：
   - 保持向后兼容：`RawPipeInitConfig` 或内部加载支持传入可选 `noise_profile_isz_path`（或 `PipelineConfig` 加 `zoom_ratio` 字段；在 `raw_pipe_process_burst()` 中当 `zoom_ratio >= 1.99f` 且 ISZ profile 已加载时自动切换使用 `hp3_profile_isz`，否则用 `hp3_profile_1x`）。
   - Logcat 打印实际选用的表：`profile=2.0x_isz` 或 `profile=1.0x`。
2. `engine/tests/test_core_cpu.cpp`：新增单测验证 `1.0x` vs `2.0x ISZ` 双表切换下 `compute_ksigma_affine()` 输出 `cvt_k` / `cvt_b` 差异符合预期。
3. [`app/openisp/jni/openisp_jni.cpp`](../app/openisp/jni/openisp_jni.cpp) & [`RawPipeNative.java`](../app/openisp/src/com/sm8650/openisp/jni/RawPipeNative.java)：透传 `hp3_eld_noise_profile_2.0x.json` 路径及 `job.zoomRatio`。
4. [`app/openisp/build_and_install.ps1`](../app/openisp/build_and_install.ps1)：打入 `assets/models/hp3_eld_noise_profile_2.0x.json`。
5. `app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java` & [`CaptureQueue.java`](../app/openisp/src/com/sm8650/openisp/pipeline/CaptureQueue.java)：首次启动同步解压 `2.0x` 噪声表并传入 `nativeCreate`。

### 步骤 4：真机门禁验收 — 判断是否需要微调模型

用同一室内/弱光场景（覆盖 `ISO 400 / 1600 / 3200 / 6400`）对比 **`2.0x ISZ` 修复前（误用 `1.0x` 表）vs 修复后（实测 `2.0x` 表）**：
- **若细节保留良好、彩噪/亮度噪点干净自然**：双表 K-Sigma 方案结案，提交报告 `reports/isz2x-noise-calibration.md`，合并 `main` 并打 tag **`v0.8.0-isz-calib`**，无需重训模型！
- **若高 ISO（`3200–6400`）仍残留明显空间相关彩噪团块、条纹或 Remosaic 棋盘/拉链伪影**：再基于已标定的 `2.0x ISZ` 物理参数 + `gt100` 干净底片，用 [`research/src/eld/finetune_pmrid_hp3.py`](../research/src/eld/finetune_pmrid_hp3.py) 做一次轻量化微调并重新量化 `W8A16` 对比。

---

## 5. 后续路线图（`2.0x ISZ` 标定收口后）

- **Phase 3C — SpectraLab 胶片模拟（`FILM` 模式）**：直接消费已就绪的 Stage 3A 纯线性 Display P3 底片 `develop_linear_display_p3_f32()`，接入 Halation / Bloom / 3D `.cube` LUT / 亮度加权颗粒 / 暗角；在 `third_party/` 记录仓库 URL、commit 与协议，大 LUT 不入库。
- **Phase 3D — 基础录像（`VIDEO` 模式）**：最简 Camera2 + `MediaRecorder` 系统硬件直录，不介入 OpenCL/HTP 管线。

---

## 6. 新对话可直接复制的开场提示词

```text
请推进 C:\Projects\sm8650-open-isp 项目进入 `2.0x ISZ` ELD 噪声标定与双表 K-Sigma 切换。

请先只读以下 4 个文件获取完整上下文：
1. AGENTS.md（设备安全红线、GBRG/W8A16/零生成式规范）
2. docs/data-contract.md（FROZEN v1.0 数据契约）
3. docs/02-phase3b-ux-and-isz-calib-handover.md（当前 v0.7.1-phase3b-ux 基线、已结案预览结论与 2.0x ISZ 标定完整步骤）
4. manifests/hp3_eld_noise_profile_1.0x.json（1.0x 噪声表基线）

目标：复用 app/raw_burst_capture 与 research/src/eld/calibrate_hp3_eld.py --zoom 2.0 采集并拟合 manifests/hp3_eld_noise_profile_2.0x.json，切出 feat/isz2x-eld-noise-profile 分支接入双表 K-Sigma 动态切换，真机对比验证是否免重训收口。
```
