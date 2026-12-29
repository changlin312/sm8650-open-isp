# Phase 1 Report: SM8650 HTP v75 实时视频降噪门禁摸底 (`exp/npu-video-denoise`)

- **分支**: `exp/npu-video-denoise` (基于 `main @ 4bdc257`)
- **测试平台**: OnePlus `PLK110` (`SM8650` / `pineapple`, Hexagon HTP v75, QAIRT `2.53.0.261127`, `perf_profile=burst`, `vtcm_mb=8`, `O=3`, `rpc_control_latency=100`, 30 帧稳态均值，剔除第 1 帧 warmup)
  > 注：当前 ADB 连接设备为同平台 SM8650 (`PLK110`)；HTP v75 架构与魅族 21 一致，接回魅族 21 后可直接复用 [run_video_denoise_bench.ps1](file:///c:/Projects/sm8650-open-isp/scripts/qnn_export/run_video_denoise_bench.ps1) 复核。

---

## 1. 现有视频与 Live Photo 管线摸底

| 管线 / 类 | 业务场景 | 传感器输入 | 中间色彩空间 & 分辨率 | 编码/输出路径 |
|---|---|---|---|---|
| `LiveVideoGlPipeline.java` | **Live Photo 实况** (`LivePhotoController`) | Camera2 `RAW10` `4000×3000 @ 30fps` → `Raw10RingPool` (6 slots) | Pass 0 `GL_R16F` (`4000×3000`) → Pass 1 `GL_RGBA16F` **Linear BT.2020 D65** (`4000×3000`) → Pass 2A **BT.2100 HLG10** (`2560×1920`, `R10G10B10A2` + `EGL_GL_COLORSPACE_BT2020_HLG_EXT`) | 直绘 `encoderEglSurface` → `MediaCodec` HEVC Main10 (`COLOR_FormatSurface`, 12 Mbps, 30fps) → `EncodedRingBuffer` (3s 环) + Pass 2B 预览 (`1080×1440`) |
| `LiveVideoGlPipeline.java` (`halfResDemosaic=true`) | **拍照取景器** (`Camera2Controller`) | Camera2 `RAW_SENSOR` `4000×3000` | 融合 2×2 quad `GL_RGBA16F` Linear BT.2020 (`2000×1500`) → Pass 2B HLG10 | 直绘 `previewEglSurface` (`1440×1080`) |
| `RawVideoGlPipeline.java` | **RAW 视频模式** (`RawVideoRecorderController`) | Camera2 `RAW10` `4000×3000 @ 30fps` (偶数/4px 对齐裁剪 + 4px halo) | Pass 0 `GL_R16F` → Pass 1 `GL_RGBA16F` **Linear BT.2020 D65** (`3840×2880` OG 4:3 默认 / `3840×2160` 16:9) → Pass 2A **BT.2100 HLG10** | 直绘 `encoderEglSurface` → `MediaCodec` HEVC Main10 (`COLOR_FormatSurface`, 60–240 Mbps, 30fps) → `MediaMuxer` MP4 + Pass 2B 预览 |
| `Hlg10GlPipeline.java` | **快速原生 ISP 视频** (`VideoRecorderController`) | Camera2 OEM ISP `HLG10` `3840×2160 @ 60/30fps` | `SurfaceTexture` (`samplerExternalOES`, **BT.2020 HLG10**) → 单 pass GLES 着色器 | 直绘 `encoderEglSurface` & `previewEglSurface` |

### 4K 与 1080p 管线对齐说明
- 阶段二训练与集成**先明确对齐 1080p 录像档位与 Live Photo**。
- 后续扩展至 **4K (`3840×2160` / `3840×2880`)** 时，**禁止**简单做“4K 下采样 → 1080p 降噪 → 双线性上采样回 4K”（会抹掉光学高频细节）；需预留**高频细节旁路（High-Frequency Detail Bypass）**：低频基底层（含噪声主体）进 1080p NPU 时域降噪，4K 原图高频残差经软阈值/边缘保护回填叠加。

---

## 2. 零 CPU 拷贝 NPU 插入点方案

**推荐方案：统一在 `BT.2020 HLG10 [0, 1]` 感知域插入 `VideoNpuDenoiserStage`**（位于 Pass 2 HNCS + HLG OETF 之后、`encoderEglSurface` / `previewEglSurface` 最终 blit 之前）。

```mermaid
flowchart LR
    A["Pass 2 输出<br/>BT.2020 HLG10 (1920x1080)"] --> B["GLES Pack Shader<br/>PixelUnshuffle(2) -> DMA-BUF<br/>x_t: [1,540,960,12] NHWC"]
    B --> C["EGLSync / Zero-Copy<br/>AHardwareBuffer / ION fd"]
    C --> D["Hexagon HTP v75<br/>VideoDenoiseNetV1<br/>(x_t, y_{t-1}) -> y_t"]
    P["2-Slot Ping-Pong<br/>y_{t-1} 驻留 ION"] --> D
    D --> P
    D --> E["Pass 3 Unpack + Residual Blend<br/>(1-a)*x_t + a*y_t"]
    E --> F["encoderEglSurface (HEVC Main10)<br/>previewEglSurface (SurfaceView)"]
```

- **原生 NHWC 零转置**：`qairt-converter` 指定 `--desired_input_layout NHWC --desired_output_layout NHWC` 后，FP32 DLC 中 `Transpose` 算子从 **3 个降为 0 个**，且与 GLES / `AHardwareBuffer` 交错内存排布完全一致。
- **时域递归零拷贝**：`input_prev` 与 `output_curr` 同尺寸 `[1, 540, 960, 12]`，通过 2-slot ION/DMA-BUF 指针乒乓常驻 NPU 侧内存。
- **防塑料感兜底**：Pass 3 保留 `Final = (1 - α) * x_t + α * y_t` 残差混合开关。

---

## 3. `VideoDenoiseNetV1` 原型设计

实现：[video_denoise_v1.py](file:///c:/Projects/sm8650-open-isp/research/src/denoisers/video_denoise_v1.py)
- **I/O 契约**：1080p 经 `PixelUnshuffle(2)` 打包为 `[1, 540, 960, 12]`（NHWC），整帧单次推理，无 tiling。
- **尺度设计**：`540/4=135`（奇数），严格使用 **3 尺度（2 次下采样）**：`540×960 → 270×480 → 135×240`。
- **结构**：EMVD 风格轻量时域融合/防拖影门控（`DW-Sep 3×3` + `Conv1×1` + `Sigmoid`）+ 3 尺度 DW-Sep U-Net 残差精修，100% HTP v75 原生算子。

---

## 4. SM8650 HTP v75 完整延迟门禁实测表（30 帧稳态，剔除首帧 warmup）

硬门禁：**纯 HTP ≤ 10.0 ms/帧** 且 **端到端 RPC ≤ 13.0 ms/帧**。

### A. 首轮基线：NCHW 布局（含 3 个隐式全帧 `Transpose`）

| 模型 | 通道 `(c0,c1,c2)` | `mid` | 参数量 | GMACs | 精度 | `.bin` | 外部 I/O | 纯 HTP (excl wait) | 纯 HTP (exec) | RPC (exec) | QNN (exec) | 门禁 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `c16` (NCHW) | `(16, 32, 64)` | 2 | 40,412 | 4.932 | `W8A8` | 0.88 MB | 17.8 MB | 4.912 ms | 5.007 ms | 5.215 ms | 6.129 ms | ✅ PASS |
| `c12_m1` (NCHW) | `(12, 24, 48)` | 1 | 18,444 | 2.867 | `W8A8` | 0.88 MB | 17.8 MB | 4.813 ms | 4.908 ms | 5.112 ms | 6.048 ms | ✅ PASS |
| `c8_m1` (NCHW) | `(8, 16, 32)` | 1 | 9,180 | 1.536 | `W8A8` | 0.84 MB | 17.8 MB | 4.875 ms | 4.973 ms | 5.178 ms | 6.114 ms | ✅ PASS |
| `c16` (NCHW) | `(16, 32, 64)` | 2 | 40,412 | 4.932 | `W8A16` | 1.19 MB | 35.6 MB | 12.529 ms | 12.628 ms | 13.250 ms | 15.204 ms | ❌ OVER |
| `c12_m1` (NCHW) | `(12, 24, 48)` | 1 | 18,444 | 2.867 | `W8A16` | 1.20 MB | 35.6 MB | 12.275 ms | 12.373 ms | 13.191 ms | 15.035 ms | ❌ OVER |
| `c8_m1` (NCHW) | `(8, 16, 32)` | 1 | 9,180 | 1.536 | `W8A16` | 1.17 MB | 35.6 MB | 12.768 ms | 12.868 ms | 13.777 ms | 15.615 ms | ❌ OVER |

### B. 补测：原生 **NHWC**（`0` 个 `Transpose`）+ **混合精度**（`uFxp_16=24` / `uFxp_8=50`）+ **`c24` 加宽**

| 模型 | 通道 `(c0,c1,c2)` | 参数量 | GMACs | 精度 | `.bin` | 外部 I/O | 纯 HTP (excl wait) | 纯 HTP (exec) | RPC (exec) | QNN (exec) | 门禁 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `c16_nhwc` | `(16, 32, 64)` | 40,412 | 4.932 | **`W8A8`** | 0.66 MB | 17.8 MB | 3.077 ms | **3.175 ms** | **3.378 ms** | 4.303 ms | **✅ PASS** (-36.6%) |
| `c16_nhwc` | `(16, 32, 64)` | 40,412 | 4.932 | **`mixed`** | 0.77 MB | 35.6 MB | 11.977 ms | **12.077 ms** | **12.672 ms** | 14.546 ms | **⚠️ HTP超 / RPC过** |
| `c16_nhwc` | `(16, 32, 64)` | 40,412 | 4.932 | **`W8A16`** | 0.74 MB | 35.6 MB | 11.625 ms | **11.727 ms** | **12.115 ms** | 14.038 ms | **⚠️ HTP超 / RPC过** |
| `c24_nhwc` | `(24, 48, 96)` | 85,980 | 10.101 | **`W8A8`** | 0.84 MB | 17.8 MB | 3.827 ms | **3.926 ms** | **4.134 ms** | 5.049 ms | **✅ PASS** (2.5×余量) |
| `c24_nhwc` | `(24, 48, 96)` | 85,980 | 10.101 | **`mixed`** | 1.00 MB | 35.6 MB | 14.274 ms | **14.373 ms** | **15.406 ms** | 17.350 ms | **❌ OVER** |
| `c24_nhwc` | `(24, 48, 96)` | 85,980 | 10.101 | **`W8A16`** | 1.05 MB | 35.6 MB | 19.732 ms | **19.834 ms** | **20.854 ms** | 22.802 ms | **❌ OVER** |

---

## 5. 核心工程结论

1. **消除 3 个 boundary `Transpose` 收益巨大**：
   - `c16 W8A8`：`5.007 → 3.175 ms`（**-1.83 ms / -36.6%**），`.bin` `0.88 → 0.66 MB`；
   - `c16 W8A16`：`12.628 → 11.727 ms`（**-0.90 ms / -7.1%**），RPC `13.250 → 12.115 ms`（RPC 已过门禁，但纯 HTP 仍超出 1.73 ms）。
2. **`mixed` 精度在 `c16` 与 `c24` 的行为分化**：
   - **`c16_nhwc`**：`mixed`（12.077 ms）反而比纯 `W8A16`（11.727 ms）慢 **0.35 ms**，因为 I/O 仍是 35.6 MiB/帧（16-bit），且在 `540×960` 全分辨率引入了 `A16↔A8` 重量化节点。
   - **`c24_nhwc`**：主干跨过 **8 MB VTCM 悬崖**，纯 `W8A16` 暴涨至 **19.834 ms**，此时 `mixed`（14.373 ms）比纯 `W8A16` 快 **27.5%**（省 5.46 ms），但仍超出 10/13 ms 门禁。
3. **35.6 MiB/帧（`2×` 16-bit 输入 + `1×` 16-bit 输出）是 10ms 硬门禁的物理瓶颈**：
   - 任何 **16-bit I/O**（无论纯 `W8A16` 还是 `mixed`）在 `540×960×12` 整帧单次推理下，纯 HTP 都在 **11.7 ms 以上**。
   - 相反，**`c24_nhwc` `W8A8`（85.98K 参数 / 10.10 GMACs）仅 3.926 ms HTP / 4.134 ms RPC**，留给 GLES + 编码器近 **29 ms** 的充裕帧预算！
   - 若坚持 10-bit HLG10 递归无 banding / 无误差累积，可行的过门禁路线有两条：
     - **A. `c16_nhwc` `W8A16` 放宽纯 HTP 门禁至 `≤ 12 ms`**（实测 **11.727 ms HTP / 12.115 ms RPC**，距 33.3 ms 帧周期仍有 **21 ms** 余量给 GL + Venus 硬编码！）；
     - **B. `c24_nhwc` `W8A8` + 阶段二 QAT（量化感知训练）+ 残差/抖动训练**（实测 **3.926 ms HTP / 4.134 ms RPC**，在训练中显式模拟 `A8` 量化与多帧递归截断误差，并用真实视频验证暗部渐变是否出现色带/粘滞噪点）。
     - **C. `PixelUnshuffle(2)` 改 `W8A16` 输入输出但只做 2 个 IO（或 `PixelUnshuffle(4)` = `[1, 270, 480, 48]`）**——如果希望进一步压低 `W8A16` 耗时可随时验证。
