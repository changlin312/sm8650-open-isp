# Phase 3 架构与交接文档 — 移动端异构计算摄影 App（`SM8650 OpenISP`）

> **交接基线**：`v0.5.0`（2026-12-22，Phase 0–2D 全部收官）  
> **说明**：本文档面向新对话启动 **Phase 3（移动端 App 封装与 Stage 3 显影）**，不覆盖历史原稿 [`docs/00-handover-baseline.md`](00-handover-baseline.md)。

---

## 1. 当前基线快照（`v0.5.0`）

| 项目 | 已核验状态 |
| :--- | :--- |
| 仓库 / GitHub | `C:\Projects\sm8650-open-isp` · `git@github.com:changlin312/sm8650-open-isp.git` · `main` **`v0.5.0`** |
| 真机硬件 / ROM | 魅族 21（`M2461` / SM8650 `pineapple`, ADB `461QYFDQ2247V`），混血 ROM `/system` ColorOS 17 `PLK110`（Android 16）+ `/vendor` 魅族 21 原厂，Kernel `6.1.194`，KernelSU `v3.3.1` |
| 主摄传感器 | 三星 HP3（`4000×3000`, `1.0×` & `2.1× ISZ` 均为 **`GBRG`**，10-bit `WhiteLevel=1023`, `BlackLevel≈64`） |
| 核心工具链（不在 Git） | QAIRT `2.53.0.261127`（`C:\QualcomnSDK\qairt\2.53.0.261127`）· Android NDK `27.2.12479018` + CMake `3.31.6`（`C:\ANDROID\Sdk`）· JDK 17（`C:\ANDROID\jdk-17`）· `build-tools/36.1.0` · `platforms/android-36` |
| 零 Gradle 构建脚本参考 | [`app/raw_burst_capture/build_and_install.ps1`](../app/raw_burst_capture/build_and_install.ps1)（`aapt2 + javac + d8 + zipalign + apksigner`） |
| 已验证模型（不在 Git） | `local_data/qnn_binaries/pmrid_hp3_eld_v1_w8a16_v75.bin`（`1.76 MiB`, `[1,4,256,256]` NCHW `uFxp_16`, `in scale=0.05798729136586189/offset=-16`, `out scale=0.05812365189194679/offset=-20`） |
| Python 环境 | Conda `sm8650-research`（Py 3.11 + torch 2.6.0+cu124 RTX 3060），调用必须设 `$env:PYTHONNOUSERSITE = "1"` |

### Phase 2D（`v0.5.0`）真机实测基线（Non-Root `shell`, `night` 8 帧 `4000×3000`）

| 指标 | 实测值 | 对标参考 |
| :--- | :---: | :--- |
| 常驻 HTP v75（`ION_ZERO_COPY`, 63 tiles） | **`90.86 – 94.73 ms`**（`1.44–1.50 ms/tile`） | 比 `qnn-net-run`（`866 ms`）快 **`9.1×`**；比 `RAW_REUSED` 快 **`13%`** |
| Stage-2 12MP（`2-slot` 常驻 worker） | **`192.74 ms`**（`pack 29.5` / `npu 91.0` / `unpack 66.3` / `blend 39.0`） | vs PC PyTorch FP32 **`78.57 dB` PSNR**, `MAE = 0.0689 DN` |
| 稳态 Adreno 750 OpenCL `HDR+`（不含一次性 `alloc_ms=918 ms`） | **`~1.15 – 1.37 s`**（`upload 20.5` / `align 426.6` / `wiener 650–893` / `dl 25.7`） | vs PC CUDA **`63.62 dB` PSNR**, `MAE = 0.0217 DN`, `N_eff = 6.514` |
| **稳态 12MP 8 帧端到端算力** | **`~1.34 – 1.56 s`**（较 Phase 2C `10.11 s` 提速 **`6.5–7.5×`**） | E2E 自适应 **`64.04 dB` PSNR**, `MAE = 0.0849 DN` |

> **新对话只需先读以下 4 个文件**：
> 1. [`AGENTS.md`](../AGENTS.md)（设备安全红线、五大工程深水坑与仓库治理规范）
> 2. [`docs/data-contract.md`](data-contract.md)（已冻结的 `FROZEN v1.0` 数据契约）
> 3. [`docs/01-phase3-handover.md`](01-phase3-handover.md)（本文档）
> 4. [`manifests/sdk-versions.yml`](../manifests/sdk-versions.yml)（QAIRT / NDK / CMake 路径与版本）

---

## 2. 产品最终态与优先级

1. **P0 — 普通拍照模式（Natural Linear-Feel ISO 21496-1 HDR，参考哈苏 HNCS 自然影调色彩）**：
   - 基于现有 `engine/` 16-bit 线性纯净底片，经 Stage 3 显影输出 **ISO 21496-1 标准 Gain Map HDR JPEG**（兼顾 Android Ultra HDR / iOS / Chrome / Lightroom）；提供开关同步保存 16-bit 线性 DNG。
   - **影调与色彩参考**：参考 **Hasselblad Natural Colour Solution (HNCS)** 理念——忠实还原画面真实明暗关系，保留黑位厚度与中灰层次，高光肩部柔和滚降且保持色度自然（避免泛白/偏洋红/青色），自然肤色与有机植被绿分离，克制高光 HDR 裕量（初始 `1.5–2.0 EV` headroom，后续可调），**绝不做暴力提亮暗部或“糖水 HDR / 塑料锐化”**。
2. **P1 — 胶片模拟模式（Film Mode — 直接复用开源仓库 SpectraLab）**：
   - 共享 Stage 1 + Stage 2 极纯净线性底片（避免传统胶片滤镜把数字彩噪放大成脏颗粒），在 Stage 3A 线性 RGB 域直接复用成熟开源仓库 **SpectraLab** 的胶片渲染管线（Halation 高光红晕 / Bloom / 3D `.cube` LUT / 亮度加权颗粒 / 暗角）。
   - 取景器 GLES 实时预览与成片共享 SpectraLab 的同一套 `LookPreset` / Shader / LUT 参数，做到所见即所得。
   - 接入前在 `third_party/` 记录 SpectraLab 的仓库 URL、固定 commit 与开源协议；大体积 LUT 资源遵循 [`AGENTS.md`](../AGENTS.md) §3.1，严禁误入库。
3. **P2（最低优先级，最后做）— 基础录像模式（Basic Video）**：
   - UI 与模式状态机仅预留 `VIDEO` 槽位；实现时采用最简 Camera2 + `MediaRecorder` 系统硬件直录（H.265/H.264 + AAC），完全不介入 OpenCL/HTP 算力管线。

---

## 3. 四层解耦架构

```text
app/ (独立包名 com.sm8650.openisp，输出目录 /sdcard/DCIM/SM8650OpenISP/)
├── ui/          # 极简取景器 + 底部模式栏 (STANDARD / FILM / VIDEO) + 参数条 (变焦/EV/帧数/α/DNG/预设)
├── camera/      # Camera2 会话管理（锁 AE/AF/AWB 抓 RAW_SENSOR 连拍 + 预览流；VIDEO 槽位预留）
├── pipeline/    # 后台单并发 CaptureQueue（快门抓完立即 copy & close Image，后台常驻 Engine 合成 + 通知相册）
└── jni/         # 轻量 JNI 桥接：DirectByteBuffer 零拷贝传 uint16 RAW 指针 + 元数据 → libmyrawpipe.so

engine/ (libmyrawpipe.so — 纯计算引擎，不掺杂 UI 逻辑)
├── api/         # 【Phase 3A 新增】稳定 C ABI 头文件 raw_pipe_api.h（create / process_burst / free / destroy）
├── core/        # 复用已有 dng_io / hp3_ksigma / bayer_tiler（新增内存 uint16 直传 & DNG 内存模板回填）
├── gpu/         # 复用已有 Adreno OpenCL HDR+（新增 pack_u16_4ch_and_luma 直传核，冷态 alloc 仅启动一次）
├── npu/         # 复用已有常驻 QNN HTP v75（2-Slot ION_ZERO_COPY, Unsigned PD）
└── develop/     # 【Phase 3 新增 Stage 3 显影与输出层】
    ├── isp_stage3.*      # LSC → Demosaic (RCD/Malvar) → AWB → CCM → 线性 Rec.709 / Display P3 FP16 RGB
    ├── hdr_iso21496.*    # HNCS 参考自然线性影调 SDR Base + 线性比例 Gain Map 参数计算
    └── film_look.*       # 对接 SpectraLab 胶片 Pass（Halation/Bloom → 3D LUT → 颗粒 → 暗角 → sRGB JPG）
```

---

## 4. 六项关键工程补充与避坑点

1. **Phase 3A Day-0 门禁（`untrusted_app` Linker Namespace 验证）**：
   - 真机 `raw_pipe_cli` 运行在 `u:r:shell:s0`，而 APK 进程运行在 **`u:r:untrusted_app`**。必须在 Phase 3A **第一步**用最小 APK 验证：
     - `dlopen("/vendor/lib64/libOpenCL.so")` 与 `libcdsprpc.so` 是否放行；
     - `QNN HTP v75` Unsigned PD + `ION_ZERO_COPY` 在 APK 进程内是否成功运行；
   - `AndroidManifest.xml` 必须声明 `android:extractNativeLibs="true"`（确保 `libQnnHtpV75Skel.so` 解压至 `nativeLibraryDir` 供 CDSP FastRPC 访问）与 `<uses-native-library android:name="libOpenCL.so" android:required="false"/>`。若 `libOpenCL.so` 被 namespace 拦截，立即停止并评估 Vulkan Compute 降级方案。
2. **内存 `uint16` 直传 GPU（零磁盘 I/O + 上传带宽减半）**：
   - 新增 OpenCL 核函数 `pack_u16_4ch_and_luma`，直接从 Camera2 `RAW_SENSOR` 的 `uint16_t*`（含 `row_stride_bytes` 与逐帧动态 `black_level[4]`/`white_level`）解包归一化到 `[0, 1]` 4ch 浮点域。省去 `8 × 24 MB` 磁盘读写与 CPU `uint16→float32` 转换，上传量从 `48 MB/帧` 减半至 `24 MB/帧`，预计 App 内稳态端到端可压至 **`~1.1–1.4 s`**。
3. **16-bit DNG 零风险写入（内存 `DngCreator` 模板）**：
   - `save_dng = true` 时，Java 层用系统 `DngCreator` 将 frame 0 输出到内存 `ByteArrayOutputStream` 得到标准 DNG 模板（自动携带完整 HP3 EXIF / `ColorMatrix1/2` / `ForwardMatrix` / `OpcodeList2` LSC GainMap），再交由已验证 Bit-Exact 的 C++ `write_bayer_dng_like_mem()` 原地回填 Stage-2 16-bit 线性像素并将 `BlackLevel=0 / WhiteLevel=65535`。
4. **ISO 21496-1 编码双轨策略**：
   - C++ `engine/develop/` 计算线性 Display P3 FP16 RGB → HNCS 自然影调 SDR Base（`RGBA8`）+ 线性比例 Gain Map（`R8`）+ ISO 21496-1 参数（`min/max/gamma/offset/headroom`）。
   - **优先方案（Android 15/16 `API 35/36` 原生）**：通过 `android.graphics.Gainmap` 挂载至 `Bitmap` 并 `compress(JPEG)`，零额外 C++ 第三方依赖、硬件加速编码、原生兼容系统相册 / Chrome / Lightroom（如需 PC CLI 离线生成再按需引入 `libultrahdr`）。
5. **`CaptureQueue` 内存与并发护栏**：
   - 12MP `RAW16` 单帧 `24 MB`，8 帧 **`192 MB`**。快门抓完立即拷入紧凑 `uint16` burst 缓冲并即刻 `image.close()` 防止阻塞 Camera2 HAL；队列上限 **`1–2` 组在途 burst** 防 OOM；准确传递 `1.0×` / `2.1× ISZ` 变焦参数与 `SENSOR_ORIENTATION` 旋转角。
6. **APK 构建策略**：
   - Phase 3A 优先延续 [`app/raw_burst_capture/build_and_install.ps1`](../app/raw_burst_capture/build_and_install.ps1) 的零 Gradle 极速脚本模式（扩展打入 `lib/arm64-v8a/*.so` 与 `assets/models/`）；若 Phase 3C 集成 SpectraLab 需要 Kotlin/Compose/Gradle 依赖，再引入最小 Gradle 构建。

### APK 内打包 QNN HTP v75 资产规范

- `lib/arm64-v8a/`：`libmyrawpipe.so`、`libQnnHtp.so`、`libQnnHtpV75Stub.so`、`libQnnSystem.so`、`libQnnHtpV75Skel.so`（运行期将 `ADSP_LIBRARY_PATH` / `CDSP_LIBRARY_PATH` 设为 `applicationInfo.nativeLibraryDir`）。
- `assets/models/`：`pmrid_hp3_eld_v1_w8a16_v75.bin`、`hp3_eld_noise_profile_1.0x.json`（首次启动解压至 `filesDir` 并做 SHA256/尺寸校验）。
- **安全红线**：独立包名 `com.sm8650.openisp`，输出仅限 `/sdcard/DCIM/SM8650OpenISP/`，严禁触碰 `/sdcard/DCIM/Camera/`、`AGC 9.6`、`/data/adb/modules/` 或已稳定的 3 个 HDR 模块。

---

## 5. `engine/api/raw_pipe_api.h` C ABI 与 `PipelineConfig` 草案

```c
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RawPipeHandle RawPipeHandle;

typedef enum {
    RAW_PIPE_MODE_STANDARD_HDR = 0,
    RAW_PIPE_MODE_FILM_SIM     = 1,
    RAW_PIPE_MODE_RAW_ONLY     = 2
} RawPipeMode;

typedef struct {
    const char* native_lib_dir;     // applicationInfo.nativeLibraryDir
    const char* model_bin_path;     // filesDir/pmrid_hp3_eld_v1_w8a16_v75.bin
    const char* noise_profile_path; // filesDir/hp3_eld_noise_profile_1.0x.json
    int32_t enable_opencl;          // 1 = Adreno 750 OpenCL HDR+
    int32_t enable_ion;             // 1 = rpcmem/ION zero-copy (2-slot)
} RawPipeInitConfig;

typedef struct {
    const uint16_t* data;           // RAW_SENSOR plane pointer (zero-copy from DirectByteBuffer)
    int32_t width;                  // 4000
    int32_t height;                 // 3000
    int32_t row_stride_bytes;       // Image.Plane.getRowStride()
    float black_level[4];           // dynamic per-frame CFA black level
    float white_level;              // 1023.0f
    float noise_profile[6];         // DNG NoiseProfile [a0,b0,a1,b1,a2,b2]
} RawBurstFrameView;

typedef struct {
    RawPipeMode mode;
    int32_t cfa_id;                 // 0=GBRG, 1=RGGB, 2=GRBG, 3=BGGR
    float iso;
    float as_shot_neutral[3];
    float color_matrix1[9];
    const float* lsc_map;           // optional (lsc_w * lsc_h * 4), NULL if unused
    int32_t lsc_w, lsc_h;
    int32_t orientation_deg;        // 0 / 90 / 180 / 270
    float alpha_shadow;             // default 0.85f
    float alpha_highlight;          // default 0.15f
    float hdr_headroom_stops;       // default 1.5f–2.0f (conservative HNCS-inspired)
    int32_t save_dng;               // 1 = fill stage2 linear 16-bit bayer output
    // Film mode (SpectraLab LookPreset overrides)
    const char* film_preset_id;
    const char* lut_cube_path;
    float halation_strength;
    float grain_strength;
    float vignette_strength;
} PipelineConfig;

typedef struct {
    double load_pack_ms;
    double hdrplus_align_ms;
    double hdrplus_wiener_ms;
    double stage2_wall_ms;
    double stage2_npu_ms;
    double stage3_develop_ms;
    double total_ms;
    float n_eff;
} RawPipeTimings;

typedef struct {
    int32_t width;
    int32_t height;
    uint16_t* bayer_u16_out;        // non-NULL if save_dng=1 (0..65535 full-range linear)
    uint8_t* sdr_rgba8_out;         // non-NULL for STANDARD_HDR / FILM_SIM
    uint8_t* gainmap_r8_out;        // non-NULL for STANDARD_HDR
    int32_t gainmap_w, gainmap_h;
    float gm_ratio_min, gm_ratio_max;
    float gm_gamma, gm_offset_sdr, gm_offset_hdr, gm_headroom_stops;
    RawPipeTimings timings;
} RawPipeOutput;

RawPipeHandle* raw_pipe_create(const RawPipeInitConfig* cfg, char* err_buf, int err_len);
int raw_pipe_process_burst(RawPipeHandle* handle,
                           const RawBurstFrameView* frames,
                           int num_frames,
                           const PipelineConfig* cfg,
                           RawPipeOutput* out,
                           char* err_buf,
                           int err_len);
void raw_pipe_free_output(RawPipeOutput* out);
void raw_pipe_destroy(RawPipeHandle* handle);

#ifdef __cplusplus
}
#endif
```

---

## 6. 分阶段实施路线与验收门禁

| 子阶段 | 核心交付 | 验收门禁 |
| :--- | :--- | :--- |
| **Phase 3A：C API + MVP 拍照外壳** | 1. **Day-0 门禁**：最小 APK 验证 `untrusted_app` 下 `libOpenCL.so` + `QNN HTP v75` Unsigned PD + `ION_ZERO_COPY`；<br>2. 实现 `engine/api/raw_pipe_api.h` + `pack_u16_4ch_and_luma` 内存直传核 + `write_bayer_dng_like_mem()`；<br>3. 升级独立 App `com.sm8650.openisp`（`STANDARD / FILM / VIDEO` 模式栏，后两项占位），常驻 `Engine` + `CaptureQueue`；<br>4. Stage 3 先落最简显影（Demosaic + AWB + CCM + sRGB JPG）+ 可选 16-bit DNG。 | 魅族 21 实拍 `1×` / `2.1× ISZ`：快门即拍即走、后台稳态 **`~1.1–1.5 s`** 出片、`/sdcard/DCIM/SM8650OpenISP/` 相册可见预览 JPG 与 DNG、非 Root 零崩溃。 |
| **Phase 3B：ISO 21496-1 自然影调 HDR** | 1. 接入 `LSC` 与参考哈苏 **HNCS** 的自然线性影调曲线（黑位/中灰/柔和肩部滚降/自然肤色植被色）；<br>2. Android `Gainmap`（ISO 21496-1 + XMP）输出 HDR JPEG；<br>3. 与原厂相机 / AGC 9.6 在系统相册与 Lightroom 同场景并排盲评。 | 系统相册 / Chrome / Lightroom 正确识别 ISO 21496-1 HDR；明暗忠实自然、无高光死白/偏色、无“糖水 HDR”感。 |
| **Phase 3C：胶片模拟模式（SpectraLab）** | 1. 登记 `SpectraLab` 至 `third_party/`（固定 commit + 协议）；<br>2. 复用其 GLES 预览 Shader + 成片胶片 Pass（Halation/Bloom + 3D `.cube` LUT + 颗粒 + 暗角）；<br>3. 接入 `FILM` 模式与预设切换/微调滑块。 | 取景器与成片影调/色彩高度一致，胶片暗部保持纯净无脏噪点。 |
| **Phase 3D（最后）：基础录像模式** | 激活 `VIDEO` 模式，Camera2 + `MediaRecorder` 硬件直录（H.265/H.264 + AAC，1080p/4K）。 | 启动/停止稳定、音画同步、与拍照模式切换无会话泄漏。 |

---

## 7. 新对话启动提示词（可直接复制）

```text
请推进 C:\Projects\sm8650-open-isp 项目（GitHub: changlin312/sm8650-open-isp）进入 Phase 3A（引擎 C API + 独立 MVP 拍照 App com.sm8650.openisp）。

请先只读以下 4 个文件获取完整上下文，不要翻旧历史：
1. AGENTS.md（设备安全红线、GBRG/W8A16/零生成式规范）
2. docs/data-contract.md（FROZEN v1.0 数据契约）
3. docs/01-phase3-handover.md（Phase 3 架构、HNCS/SpectraLab 方向、C ABI 草案与 6 项工程避坑）
4. manifests/sdk-versions.yml（QAIRT 2.53.0 / NDK 27.2.12479018 / CMake 3.31.6 路径）

当前基线：main 已发布 v0.5.0（稳态 12MP 8 帧 E2E ~1.34-1.56s，Stage-2 78.57 dB，OpenCL HDR+ 63.62 dB）。
目标：切出 feat/phase3a-app-mvp 分支，先做 Day-0 门禁（验证 untrusted_app 下 libOpenCL.so + QNN HTP v75 Unsigned PD + ION_ZERO_COPY），再落地 engine/api/raw_pipe_api.h、内存 uint16 直传 OpenCL 核、最简 Stage 3 sRGB JPG + 可选 DNG，并在 app/ 构建独立 com.sm8650.openisp App 真机实拍验收。
```
