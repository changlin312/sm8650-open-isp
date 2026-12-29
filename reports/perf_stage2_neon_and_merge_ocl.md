# Stage-2 NEON、OpenCL Merge 硬件优化与取景框流畅度专项报告

> 设备：魅族 21（`M2461` / `461QYFDQ2247V` / Snapdragon 8 Gen 3 `SM8650` / Adreno 750 / Hexagon HTP v75）
> 涉及分支：`perf/stage2-neon-and-merge-ocl`（合并至 `main @ 935a952`）、`fix/viewfinder-shutter-smoothness`（合并至 `main @ 5241d65`）
> 测试数据集：`night`（1.0×，8 帧 4000×3000 GBRG）、`isz21`（2.0× ISZ，8 帧 4000×3000 GBRG）以及实机 App 27MP 1.5× MFSR + JDD-v2 + Ultra HDR 实拍。

---

## 1. 阶段目标与最终收益

将 12MP 8 帧端到端 CLI 基线（`~2.69 s`）显著压缩，同时消除快门连拍及 OpenCL merge 期间的取景框卡顿：

- **App 内实拍（`OPENISP_SHOT_DONE`，8 帧 27MP MFSR 1.5× + JDD-v2 + Ultra HDR）**：
  - Stage 1（OpenCL align + Wiener merge）：`516.2 ms`（`cl_alloc=0.0`, `upload=6.4`, `align=111.5`, `dl=398.2`）
  - Stage 2（JDD-v2 NPU + NEON 4T）：`297.4 ms`（`s2_npu=246.2`）
  - Stage 3（GPU OpenCL RCD/MFSR/HNCS/GainMap）：`193.4 ms`
  - **`engine_total = 1007.1 ms`**（含 `jpg_ms=89.8 ms` 约 **`1.10 s`**）

---

## 2. 分阶段优化记录

### P0 — Stage 2 ARM64 NEON + 4 线程持久化线程池（`5c5fe07`）
- 向量化 `unpack_jdd_nchw_u16_and_accumulate` 与 `finalize_and_blend_jdd_rgb`，使用持久化 4 线程 `TilerThreadPool` 并行处理行块。
- 核亲和性：后续在 `fix/viewfinder-shutter-smoothness` 中跳过 Prime 超大核 `cpu7`，绑核至性能中大核 `cpu2-5`（`nice +1`, `kSpinIters = 256`），让出 `cpu7` 给 UI / RenderThread / Camera HAL。
- **验收**：
  - `test_core_cpu` `[TEST 25]`：`acc_err = 0.00e+00`, `wsum_err = 0.00e+00`, `blend_err = 2.09e-07`（**25/25 PASS**）。
  - CLI `night`：`unpack + blend` 从 `~530 ms` 压至 **`118–157 ms`**（8-chunk 复测 `pack=23.40`, `npu=373.90`, `unpack=43.46`, `blend=74.72`, **`stage2_ms=518.17 ms`**，原 `855.7 ms`）。

### P1 — OpenCL `--cl-profile` 摸底与 UMA 零拷贝异步化（`2907069`）
- 在 `opencl_dyn.{h,cpp}` / `hdrplus_opencl.{h,cpp}` / `cli/main.cpp` 中增加 `CL_QUEUE_PROFILING_ENABLE` 逐 kernel 耗时统计（`--cl-profile`）。
- 利用骁龙 UMA 特性将输入改为 2-slot `CL_MEM_ALLOC_HOST_PTR` 乒乓缓冲 `d_bayer_in_[2]` + `clEnqueueMapBuffer`/`Unmap`，并移除帧间冗余 `clFinish`。
- **验收**：与 P0 输出 **BIT-EXACT**。

### P2 — Adreno 750 OpenCL `half` / `half2` / `half4` 硬件级优化（`fa9ec51`）
- 全局缓冲（`d_ref_4ch_` / `d_alt_stack_` / `ref_pyr_` / `alt_pyr_`）降为 `half` 减半带宽；Wiener FFT 寄存器与 `__local` 使用 `half2` 并引入可分离相位表（仅最终 `acc` / `wsum` 累加保留 `float`）。
- 金字塔对齐拆分为 `align_pyramid_coarse_wg`（1.6 KB local half）与 `align_pyramid_fine_wg`（4.6 KB local half + `half4` SAD）。
- **GPU Profiling 对比（`night` 1.0×，8 帧）**：

| 阶段 / Kernel | P1 基线 (ms) | P2 优化 (ms) | 提升 |
| :--- | ---: | ---: | ---: |
| `align` 四层合计 (`L0–L3`) | 311.0 | **87.7** | **3.54×** |
| `wiener_32x32` | 392.3 | **362.0** | 1.08× |
| GPU Kernel 总计 | 751.2 | **494.6** | **1.52×** |
| `merge_ms`（含 alloc） | 1297.9 | **657.3** | **1.97×** |

- **精度门禁（对比 P1 FP32 基线）**：
  - `night`（1.0×）：RAW PSNR **`82.40 dB`**，暗部通道偏置 `<= 0.00096 DN`（门禁 `>= 65 dB`, `< 0.05 DN`）。
  - `isz21`（2.0×）：RAW PSNR **`79.07 dB`**，暗部通道偏置 `<= 0.00242 DN`。
- **反面经验归档**：尝试将 `fft2d_32x32_par` 改为 Radix-8×4 寄存器版 FFT（`half2 x[8]`）引发 Adreno 750 严重 register spill，`wiener_32x32` 从 `362 ms` 退化至 `1526 ms`（4.2× 更慢），已立即回退。

### 取景框防卡顿专项（`5241d65`）
- **EGL 高优先级上下文**：`LiveVideoGlPipeline.java` 检测 `EGL_IMG_context_priority` 并启用 `EGL_CONTEXT_PRIORITY_HIGH_IMG`（实机 `LIVE_GL_INIT ... prioHigh=true`）。
- **OpenCL 低优先级队列检测**：`opencl_dyn.{h,cpp}` 与 `hdrplus_opencl.cpp` 支持 `clCreateCommandQueueWithProperties` + `cl_khr_priority_hints`（当前 Adreno 750 驱动回退 `prioLow=0`，依靠小粒度分片与 GL 高优先级抢占）。
- **连拍期 `previewGl` 持续喂帧**：`Camera2Controller.java` 抽取 `dispatchPreviewRawBuffer(...)`，在 `copyAndCloseFrame` 拷完并立即 `img.close()` 后，将全部 8 帧连拍通过 `dst.duplicate()` 零拷贝送给 `previewGl`（并乘 `burstEttrGain` 补偿 ETTR 欠曝，避免暗闪）。
- **`wiener_32x32` 8 分片细粒度提交**：新增 `gy_offset` 参数，在 `merge_opencl` 与 `merge_opencl_u16` 中将 4 个 phase 各自拆为 `kChunks = 8` 个子 dispatch（共 32 次，每次后 `clFlush`），单次 GPU 占用从 `~93 ms` 压至 **`11.89 ms`**。
- **日志保护**：`PREVIEW_GAP` 阈值设为 `> 95.0 ms`，避免室内 14 fps 正常帧（~71 ms）冲刷 logcat。
- **验收（魅族 21 `night` 1.0×，8 分片）**：
  - `wiener_32x32`：`calls = 32`, `avg_ms = 11.890 ms`, `gpu_ms = 380.47 ms`（较 4 分片 `373.52 ms` 仅增 `+6.95 ms`）。
  - `stage2_ms = 518.17 ms`；与 `night_vf.ppm`、`night_jdd_v2_p2.ppm`、`night_merged_p2.dng` 全部 **BIT-EXACT**。
