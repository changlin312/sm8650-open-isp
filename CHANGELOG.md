# Changelog

All notable changes and milestone decisions in `sm8650-open-isp` are documented in this file.

## [Unreleased]

### Added & Fixed (Stage-3 MFSR Alignment, `CS_RGBA16F` & Mochi Camera UI)
- **Stage-3 Engine & Develop Fixes (`6d196b4`, `6f6686d`, `71aa0e5`)**:
  - Applied LSC on the JDD Stage-3 GPU/CPU path and optimized packing with precomputed `x_lut`, vertical row interpolation, and 4-thread parallelism ([hdr_iso21496.cpp](engine/develop/hdr_iso21496.cpp)).
  - Corrected 1-tile X/Y offset in `neff_map` lookup ([raw_pipe_api.cpp](engine/api/raw_pipe_api.cpp)).
  - Aligned `1.5× MFSR` detail amplitude with Stage-3 per-channel `LSC × WB` gains (`mfsr_wb_ratio_c = wb3_c / wb1_c`, Rec.709 weights `(0.2126, 0.7152, 0.0722)`) with zero Stage-1 contract changes and single `lsc_map` fetch reuse shared with highlight recovery ([hdr_iso21496.h](engine/develop/hdr_iso21496.h), [hdr_iso21496.cpp](engine/develop/hdr_iso21496.cpp), [hdrplus_opencl.cpp](engine/gpu/hdrplus_opencl.cpp), [stage3_kernels.cl.h](engine/gpu/stage3_kernels.cl.h)); verified on `461QYFDQ2247V` with `test_core_cpu` all PASS, `SELF_TEST=PASS`, warm `s3_dev=275.4 ms`, and clean 5-region 100% corner inspection.
- **Live Photo & RAW Video Pipeline Hardening (`9f217c0`)**:
  - Replaced invalid GLES 3.1 `r16f`/`r16ui` Compute PASS0 image qualifiers with core **`CS_RGBA16F`** 2×2 Bayer quad packing (`24 MB/frame`, zero compile errors, steady `30.0 fps / drop=0`) and removed redundant `fboBayer` attachment ([LiveVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/livephoto/LiveVideoGlPipeline.java), [RawVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/rawvideo/RawVideoGlPipeline.java)).
  - Fixed `LivePhotoController.stop()` vs `unpackExecutor` race with a synchronous release barrier, added `resZoom` validation for `snapIsz`, changed `RawVideoGlPipeline` to `rawBuf.duplicate()`, fixed `CaptureQueue` `verified_rmax=cached` logging & `setJpegQuality()` reset, fixed `Camera2Controller.switchCamera()` hot-switch `auto_capture` race, corrected Open Gate `OG 3840x2880` labels, unified `DEFAULT_WB_STRENGTH = 0.50f`, and archived the Open Gate NPU video denoising stop-loss summary ([video_denoise_phase2_train.md](reports/video_denoise_phase2_train.md)).
- **Unified `mochi-compose` Dark Camera UI (`022e194`)**:
  - Unified [CameraScreen.kt](app/openisp/src/com/sm8650/openisp/ui/CameraScreen.kt) controls onto `mochi-compose:0.7.0` dark theme (`MochiChip`, `MochiIconButton`, `MochiButton`, `MochiSegmentedControl`, `MochiSegmentedDefaults.colors()`).
  - Implemented a free-sliding button-aligned zoom capsule (piecewise log mapping aligned to `0.7× / 1× / 2× / 5×` centers, thumb rests at exact continuous zoom), continuous `TelemetryStrip` focal-length readout (`23f * currentZoom`), and a fixed top-right non-preset zoom badge.

### Added & Improved (`perf/stage2-neon-and-merge-ocl` & `fix/viewfinder-shutter-smoothness` — 1.0s E2E Engine & Smooth Viewfinder)
- **Stage-2 ARM64 NEON + 4-Thread Pool (`5c5fe07`, [bayer_tiler.cpp](engine/core/bayer_tiler.cpp))**:
  - Vectorized `unpack_jdd_nchw_u16_and_accumulate` and `finalize_and_blend_jdd_rgb` with ARM64 NEON and a persistent 4-thread pool pinned to A720 perf cores (`cpu2-5`, yielding Prime `cpu7` to UI/RenderThread/HAL). `[TEST 25]` `acc_err=0.0`, `blend_err=2.09e-7` (`25/25 PASS`).
- **OpenCL Merge Profiling, UMA Zero-Copy & Adreno 750 FP16 (`2907069`, `fa9ec51`, [hdrplus_kernels.cl.h](engine/gpu/hdrplus_kernels.cl.h), [hdrplus_opencl.cpp](engine/gpu/hdrplus_opencl.cpp))**:
  - Added `--cl-profile` (`CL_QUEUE_PROFILING_ENABLE`), 2-slot `CL_MEM_ALLOC_HOST_PTR` ping-pong input mapping, and removed redundant mid-pipeline `clFinish` (bit-exact vs P0).
  - Upgraded merge buffers to `half`, Wiener FFT regs/smem to `half2` with separable phase table (FP32 `acc`/`wsum` preserved), and split `coarse`/`fine` `half4` pyramid align (`align` 4 levels `311.0 → 87.7 ms`, **3.54×**; GPU total `751.2 → 494.6 ms`; `merge_ms` `1297.9 → 657.3 ms`; RAW PSNR **`82.40 dB`** on `night`, **`79.07 dB`** on `isz21`).
  - **Real in-App Meizu 21 27MP 8-frame shot (`OPENISP_SHOT_DONE`)**: Stage 1 `516.2 ms` + Stage 2 `297.4 ms` + Stage 3 `193.4 ms` = **`engine_total 1007.1 ms`** (`~1.10 s` incl. `89.8 ms` JPEG encode).
- **Viewfinder Stutter Elimination (`5241d65`, [Camera2Controller.java](app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java), [LiveVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/livephoto/LiveVideoGlPipeline.java), [hdrplus_opencl.cpp](engine/gpu/hdrplus_opencl.cpp))**:
  - Enabled `EGL_CONTEXT_PRIORITY_HIGH_IMG` (`prioHigh=true`) on `LiveVideoGlPipeline`, added `cl_khr_priority_hints` query/fallback in OpenCL (`prioLow=0` on current Adreno 750 driver), fed all 8 burst frames zero-copy to `previewGl` with `burstEttrGain` compensation, and split `wiener_32x32` into **8 tile-row sub-dispatches** (`32 calls × 11.89 ms`, `+6.95 ms` total, **BIT-EXACT**). Full report: [perf_stage2_neon_and_merge_ocl.md](reports/perf_stage2_neon_and_merge_ocl.md).

### Added & Improved (`feat/isz-v2-and-live-video-zoom`)
- **Full EXIF Lens & Focal Metadata** ([uhdr_jpeg_encoder.cpp](engine/develop/uhdr_jpeg_encoder.cpp), [openisp_jni.cpp](app/openisp/jni/openisp_jni.cpp), [CaptureQueue.java](app/openisp/src/com/sm8650/openisp/pipeline/CaptureQueue.java)):
  - Added hardware `FocalLength` (`0x920A`), `FNumber` (`0x829D`), `FocalLengthIn35mmFilm` (`0xA405`, `23mm` main base / `15mm` UW / `25mm` front scaled by zoom), and `LensModel` (`0xA434`) to native Ultra HDR EXIF output.
- **`PMRID-HP3-ISZ-v2` (`2.0× ISZ` 4.68 GMACs NPU Model)** ([train_pmrid_v2.py](research/src/eld/train_pmrid_v2.py), [npu_pmrid_v2_blind_test.md](reports/npu_pmrid_v2_blind_test.md)):
  - Added `--init-ckpt` warm-start and `jitter_corr=synth.use_spatial_corr` to `train_pmrid_v2.py`; trained `120 epochs` from `pmrid_hp3_v2_best.pth` with `pmrid_hp3_isz_v1` KD (`val_psnr: 58.274 → 58.450 dB`, `+0.176 dB`, better `val_grad` / `val_chroma`).
  - Compiled `pmrid_hp3_isz_v2_w8a16_v75.bin` (`3.91 MiB`, PC `QnnHtp.dll` **`75.97 dB`** vs PyTorch FP32) and wired as default `2.0× ISZ` asset in [build.gradle.kts](app/openisp/build.gradle.kts) / [AssetExtractor.java](app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java).
- **`1× / 2× ISZ` Zoom Support in Live Photo & RAW Video** ([LivePhotoController.java](app/openisp/src/com/sm8650/openisp/livephoto/LivePhotoController.java), [RawVideoRecorderController.java](app/openisp/src/com/sm8650/openisp/rawvideo/RawVideoRecorderController.java), [MainActivity.java](app/openisp/src/com/sm8650/openisp/ui/MainActivity.java)):
  - Unlocked `1× / 2× ISZ` zoom toggle (`CONTROL_ZOOM_RATIO`) on Cam 0 in both Live Photo and 4:3 Open Gate RAW Video modes with `+0.10f` Remosaic chroma NR boost at `2×` and automatic `iszActive=true / sensorMode=1` cover routing for Live Photo.

### Added & Improved (`exp/npu-pmrid-v2-distill` — `PMRID-HP3-v2` + Live Photo Alignment)
- **Distilled High-Capacity `PMRID-HP3-v2` NPU Denoiser** ([train_pmrid_v2.py](research/src/eld/train_pmrid_v2.py), [eval_pmrid_v2_blind_test.py](research/src/eld/eval_pmrid_v2_blind_test.py), [npu_pmrid_v2_blind_test.md](reports/npu_pmrid_v2_blind_test.md)):
  - Upgraded training with frozen `PMRID_HP3_ELD_v1` cosine-annealed KD, RGGB-safe D4 augmentation, Model EMA (`0.995`), and `bfloat16` AMP with FP32 loss (`val_psnr: 58.562 → 58.954 dB`, beating teacher `58.813 dB` and improving `val_grad` / `val_chroma`).
  - Documented JSR local intensity-scale equivariance vs. standard K-Sigma decision and probed `FP16` HTP v75 build (`7.68 MiB` vs `W8A16` `3.91 MiB`).
  - **SM8650 HTP v75 silicon verified**: **`1.81 ms/tile`** steady-state (excl. wait; `4.68 GMACs`, `4.0×` compute vs `v1` at `1.69×` latency), **`86.84 dB`** mean linear PSNR vs PyTorch FP32 (`+15 dB` over `v1`), max `|ch_bias| = 0.02665 DN`, and **bit-exact** Root vs Non-Root `shell` parity. Integrated as default `1×` NPU asset in [build.gradle.kts](app/openisp/build.gradle.kts) / [AssetExtractor.java](app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java).
- **Live Photo Cover-to-Video Exposure Alignment** ([LivePhotoController.java](app/openisp/src/com/sm8650/openisp/livephoto/LivePhotoController.java)):
  - Empirically calibrated ColorOS Gallery brightness between static Ultra HDR cover and embedded HLG10 video via temporary slider; froze **`exposureGain = 0.38f * globalScale`**, removed temporary slider, and updated defaults for `wbStrength` (`0.50 → 0.55`) and `vibrance` (`0.00 → 0.40`).
- **T04 On-Device Verification & Outdoor Supplemental GT Manifest** ([v1_7_0_s1_s2_verification.md](reports/v1_7_0_s1_s2_verification.md), [gt_datasets.md](manifests/gt_datasets.md)):
  - Verified `test_core_cpu` `24/24 PASS`, `SELF_TEST=PASS` (`ION_ZERO_COPY`, `pmrid_hp3_v2`), 27MP landscape/portrait EXIF + Display P3 + 1/4 GainMap, and Live Photo (`7.28 MB`, `30.23 fps`).
  - Archived 6 outdoor `1.0x ISO 100` OpenISP DNGs into git-ignored `local_data/raw_datasets/hp3_clean_gt_outdoor_supp/` with SHA-256 manifest and mandatory `< 0.065` linear shadow-masking policy.

### Planned
- **Phase 3C (`SpectraLab` Film Simulation)**: Halation/Bloom + 3D `.cube` LUT + luminance-weighted grain + vignette.

## [1.6.0] - 2026-12-27

### Added & Improved (M7 — App & Engine Performance Optimization, `26e80b0`..`9dc4fb6`)
- **Full-GPU Stage-3 Pipeline on Adreno 750 OpenCL** ([stage3_kernels.cl.h](engine/gpu/stage3_kernels.cl.h), [hdrplus_opencl.cpp](engine/gpu/hdrplus_opencl.cpp), [hdr_iso21496.cpp](engine/develop/hdr_iso21496.cpp)):
  - Migrated the entire 12MP RCD demosaic + highlight-edge Defringe + 3×3 median & 5-tap rational FCS + 1.5× Catmull-Rom + 5×5 MFSR detail injection + HNCS Display P3 + Color Science v4.0 + ISO 21496-1 GainMap + rotation to Adreno 750 OpenCL.
  - Reuses dead Stage-1 OpenCL buffers (`d_ref_4ch_`, `d_acc_`, `d_bayer_in_`, `d_alt_stack_` via `clCreateSubBuffer`, `d_mfsr_y_`, `d_mfsr_gw_`) with **zero extra GPU VRAM** and skips 81 MB MFSR detail GPU→CPU readback (`mfsr_keep_on_gpu`).
  - **Meizu 21 27MP 8-frame benchmark**: `s3_dev` dropped from **`1,547.5 ms → 429–439 ms` (-72.3%)**, `mfsr15` dropped from **`672.7 ms → 205.0 ms` (-69.5%)**, and cold-launch `engine_total` dropped from **`~3,700 ms → 1,664.7 ms` (-55%, 2.2× faster)** with `verified_gm=true` and `24/24` ARM64 unit tests passing.
- **OpenCL Program Binary Disk Cache & Async Buffer Pre-Allocation** ([opencl_dyn.cpp](engine/gpu/opencl_dyn.cpp), [hdrplus_opencl.cpp](engine/gpu/hdrplus_opencl.cpp), [raw_pipe_api.cpp](engine/api/raw_pipe_api.cpp)):
  - Added FNV-1a 64-bit source-verified OpenCL binary disk cache (`opencl_hdrplus_s3.bin`), cutting cold OpenCL initialization from `~450–600 ms` to **`36 ms`**.
  - Added low-priority background pre-allocation of default 8-frame `4000×3000` + 27MP MFSR OpenCL buffers after engine init, eliminating cold-shot `cl_alloc` (`142.8 ms → 0.0 ms`).
- **Stage-1/2 & JNI Vectorization** ([hdrplus_kernels.cl.h](engine/gpu/hdrplus_kernels.cl.h), [bayer_tiler.cpp](engine/core/bayer_tiler.cpp), [openisp_jni.cpp](app/openisp/jni/openisp_jni.cpp)):
  - Vectorized `nativeUnpackRaw10ToU16` with ARM64 NEON (`vst4q_u16`, 32 px/iter), optimized OpenCL MFSR structure tensor & `__local` separable 5-tap detail gate, parallelized Stage-2 `acc`/`wsum` zero-init across 4 threads, vectorized `fill_quad_luma_row` with NEON, and scaled `finalize_and_blend_bayer` to 5 threads.
- **Preview, Live Photo & Video GPU Bandwidth Reduction** ([LiveVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/livephoto/LiveVideoGlPipeline.java), [RawVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/rawvideo/RawVideoGlPipeline.java)):
  - Added fused half-res 2×2 Bayer preview shader (`PASS1_HALF_DEMOSAIC_FRAG`) for Photo preview (`1440×1080`), skipping Pass 0 and cutting Pass 1 fillrate/bandwidth **4×** with identical HLG10 color science.
  - Eliminated redundant `fboHlg + Pass 3A` full-res copy in both `RawVideoGlPipeline` (saves **88.4 MB/frame** & 44 MB VRAM, recording GPU time `32.2 ms → 4.9–5.5 ms`) and `LiveVideoGlPipeline` (saves **~39 MB/frame** & 20 MB VRAM, steady **30.0 fps**).
  - Eliminated 30fps per-frame Java/GL heap allocations across Photo, Live Photo, and RAW Video controllers & GL pipelines.
- **Faster 27MP Ultra HDR JPEG IO** ([CaptureQueue.java](app/openisp/src/com/sm8650/openisp/pipeline/CaptureQueue.java)):
  - Promoted `OpenISP-IO` from `THREAD_PRIORITY_BACKGROUND` (A520 LITTLE cgroup) to `THREAD_PRIORITY_LESS_FAVORABLE` (A720 perf cores), buffered MediaStore output (256 KB), and switched one-time GainMap verify decode to 1/8 subsampling (`jpg_ms: 772 ms → 572.6 ms` on first shot, `~450 ms` steady).

### Fixed
- **Initial 1–2s RAW Video Recording Stutter & Frame Drops** ([RawVideoRecorderController.java](app/openisp/src/com/sm8650/openisp/rawvideo/RawVideoRecorderController.java), [RawVideoGlPipeline.java](app/openisp/src/com/sm8650/openisp/rawvideo/RawVideoGlPipeline.java)):
  - Decoupled `startRecordingInternal()` / `stopRecordingInternal()` off `camHandler` onto dedicated `OpenISP-RawVideoRec` thread, pre-warmed AAC track format with 0-rebased audio PTS, set HEVC `KEY_PRIORITY=0` & `KEY_OPERATING_RATE=60`, and raised `rawReader` (`6 → 10`) & GL `MAX_IN_FLIGHT` (`2 → 4`, `URGENT_DISPLAY`).
  - **Meizu 21 4:3 Open Gate `3840×2880` HLG10 verification**: sec-1/2 `inputFps` improved from **`24/24 → 31/30 fps`**, total drops from **`31 → 0`**, and final MP4 frame rate from **`22.8 fps → 29.6 fps`**.
- **Lifecycle Memory Leaks, Duplicate Camera Open & UI-Thread Mode-Switch Stalls** ([Camera2Controller.java](app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java), [LivePhotoController.java](app/openisp/src/com/sm8650/openisp/livephoto/LivePhotoController.java), [MainActivity.java](app/openisp/src/com/sm8650/openisp/ui/MainActivity.java)):
  - Fixed 192 MB `rawBufPool` invalidation bug in `Camera2Controller` and 192 MB native U16 leak in `LivePhotoController`; guarded duplicate `openCamera()` race; offloaded blocking `stop()`/`start()` mode switches to a serialized background `modeSwitchExecutor`.

## [1.5.0] - 2026-12-27

### Added & Improved
- **4:3 Open Gate RAW10 Live Photo Mode (`feat/og-live-photo`, 4th independent mode 「实况」)**:
  - **Android Motion Photo Format 1.0 (v2) + Ultra HDR Muxer** ([MotionPhotoMuxer.java](app/openisp/src/com/sm8650/openisp/livephoto/MotionPhotoMuxer.java)): Rewrites Primary `APP1 XMP` (`GCamera:MotionPhoto="1"`, `Container:Directory` in strict `Primary → GainMap → MotionPhoto` order) while precisely patching `APP2 MPF` offsets so Ultra HDR `GainMap` (`hasGainmap=true`) remains 100% intact across ColorOS Gallery, Google Photos, and Xiaohongshu.
  - **Zero-Conflict Overlapping Rapid Capture**: 6-slot JNI Off-Heap ref-counted `4000×3000 RAW10` ring pool ([Raw10RingPool.java](app/openisp/src/com/sm8650/openisp/livephoto/Raw10RingPool.java)) + shared continuous `HEVC Main10 HLG10` (`2560×1920`, `12 Mbps`, 0.5s IDR cadence) + 48kHz Stereo AAC circular GOP buffer ([EncodedRingBuffer.java](app/openisp/src/com/sm8650/openisp/livephoto/EncodedRingBuffer.java)). Supports back-to-back shutter presses within 1.5s with zero-copy packet sharing and zero OOM.
  - **Zero-Stutter Deferred 12MP Cover Pipeline**: Locks Live Photo cover to 12MP (`4000×3000` Ultra HDR, `~1.47s`) and defers OpenCL/NPU cover compute until active 1.5s post-roll finishes, eliminating mid-clip GPU contention (`max frame gap: 232.4 ms → 33.3 ms`, `92/92` frames at `30.14 fps`) while keeping total single-file size under **10 MB** (verified **`7.97 MiB` / `8.35 MB`**).
- **Unified 10-bit HLG10 RAW-to-GPU Preview & Preview-to-Photo Parity**:
  - Upgraded Photo mode ([Camera2Controller.java](app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)) to render via the same 10-bit HLG10 HNCS RAW-to-GPU pipeline (`1080×1440` 4:3 viewport, digital/ISZ zoom preview scaling, live Atmosphere/Restore WB sync) as Live Photo and 4:3 Open Gate Video.
  - Aligned GPU preview filmic blend (`74/26`) and base midtone saturation (`1.00 + midtone gate` with `0.78×` skin protection) with Stage-3 C++ output for WYSIWYG color consistency.
- **Color Science v4.0 (`885bdef`) & Global Hue-Preserving Natural Vibrance**:
  - Added global **Natural Vibrance (`0.00–1.00`, step `0.05`, default `0.00`)** slider in [SettingsActivity.kt](app/openisp/src/com/sm8650/openisp/ui/SettingsActivity.kt) affecting Photo, Live Photo, and Video: boosts muted colors, protects skin tones (`0.55×`), and clamps scalar gain against `[0, 1]` gamut bounds for **0° hue shift** at Display P3 / BT.2020 gamut edges.
  - Refined pale yellow-wood purity (tightened foliage guard to `g > 1.06 * r` + restrained `-2.2%` yellow-green cleanup) and calibrated light cyan-aqua (`0.30` baked `+0.084 G / -0.114 B` hue rotation + restrained airy lightness lift) across Stage-3 C++ and GPU pipelines.
- **Gallery UX**: Default thumbnail viewer in [MainActivity.java](app/openisp/src/com/sm8650/openisp/ui/MainActivity.java) now opens **Google Photos** (`com.google.android.apps.photos`) with graceful system fallback.

### Fixed
- **Mode-Switch Preview Freeze (`实况 ↔ 视频`)**: Initialized `surfaceWidth/surfaceHeight` from `SurfaceHolder.getSurfaceFrame()` in `start()` across `Camera2Controller`, `LivePhotoController`, and `RawVideoRecorderController`, eliminating the deadlock when switching between modes sharing identical `1080×1440` surface buffers.
- **`ImageReader` `maxImages` Crash During Live Burst**: Increased `rawReader` slots to `8`, tightened pending image cap to `3`, and added safe `IllegalStateException` recovery in `LivePhotoController.onRawImageAvailable()`.

## [1.4.2] - 2026-12-27

### Added & Improved
- **4:3 Open Gate RAW-to-GPU 10-bit HLG10 Video & Fast ISP-Bypass 4K60 Video** (`d864aa7`..`738374c`):
  - Added `RawVideoRecorderController`, `RawVideoGlPipeline`, and `RawColorScience` for clean-room 4:3 Open Gate (`3840×2880`, hot-switchable to 16:9 4K) 10-bit HLG10 HEVC Main10 video calibrated to ITU-R BT.2408 reference white (`+15%` exposure anchor tuning) with 48kHz Stereo AAC.
  - Added `VideoRecorderController` for ISP-bypass 4K60 HLG10 fast video mode.
  - Replaced save Toast popups with a non-blocking camera-body status LED indicator (`RAW` orange / `PROC` cyan / `REC` red / `SAVED` emerald).

## [1.4.1] - 2026-12-26

### Fixed
- **Camera2 `SurfaceHolder` `1080×1080` Vertical Stretch Race**: Strictly gate `CameraDevice.createCaptureSession()` in [Camera2Controller.java](app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java) on `surfaceChanged(holder, fmt, previewSize.width, previewSize.height)` confirming `1440×1080` before session creation, eliminating the `4/3` vertical stretch (`geomBufferSize=1080×1080`, `scale y=1.2787`) on cold start (`5/5` Meizu 21 cold-start SurfaceFlinger checks verified `scale x=0.9593, y=0.9590`).

## [1.4.0] - 2026-12-26

### Added & Improved
- **Unified Hasselblad `#F26E22` × `mochi-compose` Camera & Settings UI (`feat/ui-mochi-phase1`)**:
  - Migrated `app/openisp/` to a self-contained Gradle + Kotlin `2.3.0` + Jetpack Compose + `mochi-compose:0.7.0` + `mochi-icons:0.7.0` build (`build_and_install.ps1` now runs `assembleRelease` with debug signing, eliminating Android 15/16 debuggable 16 KB warnings while preserving `engine/build_android.ps1` and uncompressed QNN model/JSON asset staging).
  - Introduced [OpenIspTheme.kt](app/openisp/src/com/sm8650/openisp/ui/theme/OpenIspTheme.kt) locked to Hasselblad shutter orange (`#F26E22`) with **all liquid glass / live blur disabled** for zero preview latency and zero emojis across the UI (replaced with crisp Lucide vector icons).
  - Rebuilt [SettingsActivity.kt](app/openisp/src/com/sm8650/openisp/ui/SettingsActivity.kt) in clean light mode (`#F5F5F7` canvas + pure white G2 rounded grouped cards, `MochiLargeTitleScaffold`, `MochiListSliderRow`, `MochiSwitch`, `MochiSegmentedControl`, `MochiConfirmationDialog`, plus `双轴水平仪` and `显示工程调试 HUD` toggles).
  - Rebuilt the camera main screen ([CameraScreen.kt](app/openisp/src/com/sm8650/openisp/ui/CameraScreen.kt) hosted by [MainActivity.java](app/openisp/src/com/sm8650/openisp/ui/MainActivity.java)) while preserving native `SurfaceView`, `Camera2Controller`, and `CaptureQueue`: minimal top utility strip, 4-corner framing marks, calm monospace telemetry bar, `MochiSegmentedControl` (`0.7× / 1× / 2× / 5×`) + expandable zoom rail, spring-animated Hasselblad precision tick dial drawer (`ISO / S / EV` with `origin=0` EV slider), `拍照 / 视频` mode switch, and machined `#F26E22` mechanical shutter button with background queue arc + flip camera button.
  - Added precision **two-stage dual-axis spirit level** ([SpiritLevelOverlay.kt](app/openisp/src/com/sm8650/openisp/ui/SpiritLevelOverlay.kt)): Stage 1 horizontal Roll snap (`≤ 0.45°`, soft amber + `CLOCK_TICK` haptic), Stage 2 full Roll+Pitch lock (`≤ 0.45° & ≤ 0.70°`, vivid `#F26E22` + `CONFIRM` haptic), automatic GCam-style top-down crosshair mode (`≤ 0.60°`), and auto-fade on steep tilts.
  - Replaced App launcher icons (`mdpi`–`xxxhdpi`) with a bespoke matte dark graphite Hasselblad optical lens icon featuring generous breathing room and a crisp upper-right `#F26E22` indicator dot.

### Fixed
- **Intermittent Viewfinder Aspect-Ratio Stretch**: Synchronized `SurfaceHolder.setFixedSize(previewSize)` and 3:4 layout (`applySurfaceViewLayoutSync`) on the UI thread before `CameraDevice.createCaptureSession()` in `Camera2Controller.java`, and locked the Compose viewfinder container to `aspectRatio(3f / 4f)` in `CameraScreen.kt`.

## [1.3.2] - 2026-12-26

### Added
- **Configurable Natural WB Atmosphere Strength Slider (`feat/wb-strength-slider`)**:
  - Added `wb_natural_strength` (`0.00–1.00`, step `0.05`, default `0.50` matching v3 calibration) end-to-end across Stage-3 (`hdr_iso21496.{h,cpp}`), C API (`raw_pipe_api.{h,cpp}`), JNI, `OpenIspSettings`, and `SettingsActivity` with live readout, `0.25 / 0.50 / 0.75 / 1.00` quick presets, auto-dimming when `还原 (AWB)` is selected, and reset-to-defaults support (`TEST 22` verified `0.00 -> AWB identity`, `0.50 -> 3161K`, `1.00 -> ~3336K`; 24/24 PASS).

## [1.3.1] - 2026-12-26

### Improved
- **Smooth Center-Weighted Geometric-Mean Metering (`fix/center-metering-stability`)**:
  - Upgraded default no-subject `ROI_CENTER` metering in `compute_global_roi_ev()` (`engine/develop/hdr_iso21496.cpp`) from a hard-edged 35% box median to a full-frame smooth center-weighted Gaussian log-geometric mean ($\sigma = 0.36$) with `P99.0` spotlight clamping, eliminating sudden exposure jumps when panning slightly across high-contrast boundaries (e.g., bright monitor next to black desk) while keeping `< 1%` spotlight immunity (`spot_diff = 0.0000 EV`) and preserving exact weighted-median anchoring for explicit `FACE` / `TAP` ROIs (`[TEST 21d]`: `pan_jump = 0.335 EV` on a `4.55 EV` hard split; `0.071 ms` overhead; 24/24 PASS).

## [1.3.0] - 2026-12-25

### Added & Improved
- **Dedicated Camera & Develop Settings Page (`feat/settings-page`)**:
  - Added centralized persistent store `OpenIspSettings.java` and dark camera-native `SettingsActivity.java` (`v1.3.0-settings`, `versionCode=5`), covering **Output & Quality** (JPEG Quality `85–100` slider + `88 / 92 / 95 / 98 / 100` presets, 16-bit DNG RAW, 27MP 1.5× MFSR, Ultra HDR Headroom), **Exposure & Color** (`自然 / 还原` WB, `全局 ROI / 旧基线` metering policy), **Burst & NPU Denoise** (Auto / 4 / 6 / 8 frames, Adaptive / Full-AI $\alpha$), and one-click **「恢复全部默认设置」** with confirmation dialog.
  - Decluttered `MainActivity` top utility bar to 5 roomy chips (`RAW | WB:自然 | 27M | HDR:2.3 | ⚙ 设置`) with two-way live sync and live `Q92 JPEG / +DNG` indicator badge.

## [1.2.1] - 2026-12-25

### Fixed
- **Zero-Crop Outer Border False-Color Fringe Fix (`fix/rcd-border-reflect`)**:
  - **Stage-1 HDR+ Wiener Merge (`hdrplus_kernels.cl.h`, `hdrplus_opencl.cpp`)**: Added smooth cubic border-weight guard (`wsum < 0.25`) in `normalize_and_unpack_bayer` and `merge_cpu` that blends outer border pixels (where single-tile Hann window `wsum` dropped to `5.8e-6`, amplifying FFT leakage `~400×` into saturated magenta/green/yellow blobs) cleanly back to the DPC-filtered reference frame (`ref_4ch`) with zero interior impact (`ws >= 0.25 -> blend = 1.0`).
  - **Stage-3 RCD Demosaic (`rcd_demosaic.cpp`)**: Replaced border `clamp_i` with Bayer-phase-preserving mirror reflection (`reflect_bayer`) across full `kHalo` padding on all 4 edges (`[TEST 24]`: `ramp_border = 0.0000`, `checker border=0.0532 <= interior=0.0928`; 24/24 PASS).
  - Verified on Meizu 21 (`27MP 6000×4500`, zero cropping): top-row `max_chroma` dropped from `173 -> 29` (`mean_ch: 43.9 -> 9.3`) and right-edge `max_chroma` dropped from `130 -> 33` (`mean_ch: 34.2 -> 9.2`), matching interior noise floor pixel-for-pixel.

## [1.2.0] - 2026-12-25

### Added & Improved
- **Global Subject-Anchored Metering & Natural Human-Adaptation WB** (`docs/02-global-metering-atmosphere-wb.md`, `reports/global_metering_atmosphere_wb.md`):
  - **Pure Global ROI Exposure (`compute_global_roi_ev`)**: Computes weighted median $L_{\text{roi}}$ (priority: Camera2 `STATISTICS_FACE_DETECT_MODE_SIMPLE` face ROI > 22% tap-to-focus window > 35% center Gaussian region) and `P99.0` highlight guard (`< 1%` spotlight immunity, `spot_diff = 0.0000 EV`), applying a single uniform global gain $\Delta\text{EV}_{\text{global}} \in [-0.3, +1.0]\text{ EV}$ with low-`BV` night attenuation and automatic bypass under Pro manual / EV-locked shooting.
  - **Natural Restrained Look**: Disables Stage-3 `log2` local shadow lift (`local_shadow_lift = 0.0`) by default under global mode (cutting 27MP Stage-3 runtime by `~468 ms` on Meizu 21) and reins in extra midtone saturation boost (`sat_boost_scale = 0.25`) to preserve authentic light-shadow contrast and Hasselblad/film-like restraint.
  - **CIE 1960 `tanh` Soft-Saturating Natural WB (`resolve_atmosphere_wb`)**: Exact `(CCT, Duv)` decoupling (`0.00 K` / `7.1e-15` round-trip), pre-ETTR metered `BV` branching, face protection (`0.72×`), sublinear `tanh` soft saturation under extreme warm tungsten (`2700K–3000K`), and anti-green warm-amber locus compensation (`+0.000075/mired`, cap `+0.0022`) so warm light renders cleanly without yellow-green tint.
  - **App UI & Offline CLI**: Added persistent `WB:自然` (default) / `WB:还原` toggle in `MainActivity.java`, `--develop-dng` offline Stage-3 A/B mode in `raw_pipe_cli`, and 3 new unit tests (`[TEST 21–23]`, `0.033 ms` per-shot overhead; 23/23 PASS).

## [1.1.0] - 2026-12-25

### Added & Improved
- **P0 — Spatial $N_{\text{eff}}(x,y)$ + ELD $\text{SNR}_{\text{eff}}$-Driven Adaptive NPU Blend** (`b7efc52`, `reports/iq_p0_spatial_neff_snr_blend.md`):
  - Exported 5-tap Gaussian-smoothed per-tile `SpatialNeffMap` ($N_{\text{eff}}(x,y) \in [1.0, N]$, `0.15 ms` on 12MP) from Stage-1 OpenCL & CPU Wiener merge.
  - Replaced legacy luma-only linear blend in `finalize_and_blend_bayer()` with 3×3-guided quad luma + pre-`G_ettr` calibrated ELD noise model (`1.0×` / `2.0× ISZ` / `0.7× UW`) + thread-safe 1024-entry `log2` / Logistic Sigmoid LUT (`+16.6 ms` host 12MP delta, `172.5–181.2 ms` Stage-2 wall on Meizu 21; `[TEST 18]`), boosting static dark-region texture retention by `+3.2%–4.7%` while automatically raising $\alpha$ on moving objects and noisier ISZ/UW sensors.
- **P1 — Pre-Alignment 8-Neighbor Bayer DPC, EV100-Aware Auto-ETTR & `0.7×` UW Night Burst** (`cd86a95`, `reports/iq_p1_dpc_ettr_uw.md`):
  - Added texture-safe same-color 8-neighbor hot/dead pixel removal in OpenCL `pack_u16_4ch_and_luma` / `pack_4ch_and_luma` and CPU reference (`[TEST 19]`: `hot_err=0`, `dead_err=0`, `HF texture max_diff=0`).
  - Upgraded Auto-ETTR in `Camera2Controller.java` with live `EV_100` highlight-clipping estimation: relaxes up to `-1.50 EV` under low-ISO strong backlit scenes and recovers promptly to `0 ~ -0.30 EV` at high-ISO night (`ISO >= 1200 -> 0.00 EV`).
  - Added `0.7×` UW extreme low-light adaptive `10–12` frame burst (`ISO >= 800 -> 10f`, `ISO >= 1200 -> 12f`; main cam remains at `4/6/8f`).
- **P2 — Stage-3 Soft-Shoulder / Night Contrast, JPEG Q92 Default & System Default Camera Intent** (`7f39944`, `reports/iq_p2_stage3_jpeg_eval.md`):
  - Tuned Stage-3 SDR/HDR highlight soft-shoulder (`k=0.46`, `k_hdr=0.58`, keeping `2.3 EV` total headroom unchanged) and added high-ISO (`> 800`) local shadow lift damping (`[TEST 20]`).
  - Verified `27M` Ultra HDR JPEG `Q88 / Q90 / Q92 / Q95` on Meizu 21 (all `verified_gm=true` on ColorOS 17) and set default to **`Q=92`** (`-27.3%` file size vs `Q=95`).
  - Registered `STILL_IMAGE_CAMERA` / `STILL_IMAGE_CAMERA_SECURE` intent-filters in `AndroidManifest.xml` (`v1.1.0-iq-adaptive`, `versionCode=4`) so `SM8650 OpenISP` can be chosen as system default camera without touching `AGC 9.6` or stock camera.

## [1.0.0] - 2026-12-24

### Added
- **1.5× (27MP, `6000×4500`) Handheld Sub-Pixel MFSR Default Mode** (`eff372f`, `ab02b4a`, `reports/mfsr_1_5x_27mp.md`):
  - Adreno 750 OpenCL `mfsr_splat_1_5x` (Wronski structure-tensor anisotropic kernel + noise-calibrated zero-ghosting robustness) and `mfsr_detail_gate_1_5x` (5×5 Gaussian detail extraction + multi-frame SNR gate, returning `54 MB` `int16` detail + `27 MB` `uint8` gate).
  - Stage 3 5-thread strip-tiled Catmull-Rom upsampling + SNR-gated Laplacian detail replacement in `engine/develop/hdr_iso21496.cpp` (`[TEST 17]`: `flat_seam=0`, `tex_grad=728.0`, `flat_grad=0.0`), yielding `+10.8%–12.4%` `lap_hf` on 1.0× bursts with `0.0%–0.1%` `chroma_hf` change.
  - Seamless zoom-adaptive switching in `MainActivity.java`: auto-enables `27M` on `CAM_MAIN` at `1.0×–1.99×` (`4500×6000` at `1.0×`, `3996×3000` at `1.5×`), silently falls back to `12M` on `≥ 2.0× ISZ` / `0.7× UW` / Front while preserving user toggle preference (`27M / 12M` chip).
- **Q1–Q4 Image Quality Optimization Suite** (`b967ec4`..`f506e85`):
  - **Q1 (`reports/iq_q1_isz_npu_v1.md`)**: Extended `noise_synth.py` with 3×3 spatial-correlated noise & channel asymmetry, fine-tuned `PMRID_HP3_ISZ_v1` (`57.25 → 58.29 dB` val PSNR, `-6.2 to -12.4 dB` real 2.0× dark blotches), compiled `W8A16` HTP v75 binary (`1,794,048 B`, `70.46 dB` W8A16 PC verify), and added dual-context `ION_ZERO_COPY` switching in `QnnHtpRunner` (`0 ms` switch).
  - **Q2 (`reports/iq_q2_hlrec_defringe.md`)**: Added chroma-aware `reconstruct_highlight_wb()` in Stage 3A/3B and luma-preserving highlight-edge purple/CA defringe in `rcd_demosaic.cpp` (`[TEST 14a/14b]`: `fringe_drop=77.5%`, `flower_keep=100.00%`, `seam=0.00e+00`).
  - **Q3 (`reports/iq_q3_hdrplus_ettr.md`)**: Implemented Google HDR+ **Auto-ETTR** uniform underexposure (up to `-1.25 EV` at `ISO <= 200`) in `Camera2Controller.java`, linear exposure recovery (`exposure_scale` up to `4.0f`), and halo-free local shadow lift.
  - **Q4 (`reports/iq_q4_handheld_mfsr.md`)**: Validated PC GPU Handheld MFSR on 4 real 8-frame bursts and ported parabolic sub-pixel alignment + 2D FFT Fourier phase-shift fusion (`HdrPlusConfig::enable_subpixel_mfsr`, `~8 ms` on Adreno 750, `[TEST 16]`).
- **Stage 3 Tone & Physical Ultra HDR v2** (`570e177`, `e748932`):
  - Upgraded Stage 3 analysis to anti-aliased `2×2` sub-grid sampling + 2-pass separable 5-tap log2 bilateral filter (`sigma_r = 1.6 EV`), C1-smooth monotonic shadow-lift rolloff (`[TEST 15b] max_drop=0`), subtle Base-Detail shadow micro-contrast, physical soft-knee HDR highlight curve, `99.5%` percentile `ratio_max`, and **`2.3 EV`** default HDR headroom.
- **Engine & App Performance (`47c579c`)**:
  - Foreground QoS / IO decoupling, 2-channel real-FFT Wiener merge, NEON Stage 2/3 paths, and dynamic HTP power management.
- **50MP (`8000×6000`) RAW Probe Gate (`reports/50mp_m0_probe.md`)**:
  - Documented `docs/plan-50mp-mode.md` and verified on Meizu 21 across 4 Camera2 configurations (`RAW_SENSOR` & `RAW10`, mixed & RAW-only sessions): HAL outputs `12MP` payload (`24 MB` / `15.12 MB`) in the top quarter of `8000×6000` buffers (**NO-GO**, probe hooks cleanly reverted).

## [0.9.0-multi-lens] - 2026-12-23

### Added
- **Multi-Lens Support & `0.7×` Ultra-Wide ELD Calibration** (`50643d2`):
  - Calibrated Cam 3 (`0.7× UW`) ELD noise profile (`manifests/uw_eld_noise_profile_0.7x.json`) and enabled independent `0.7× UW / 1.0× Main / Front` switching in `Camera2Controller` & `raw_pipe_api`.

## [0.8.0 - 0.8.3] - 2026-12-22 ~ 2026-12-23

### Added & Fixed
- **`v0.8.0-isz-calib`** (`adbad40`): `2.0× ISZ` ELD noise calibration (`manifests/hp3_eld_noise_profile_2.0x.json`), dual-table `K-Sigma`, and preview layout aspect fix.
- **`v0.8.1-rcd-isz-crop`** (`4c24d78`): RCD (Ratio Corrected Demosaicing) in WB domain, real HAL `iszActive` detection, and even-aligned digital zoom crop.
- **`v0.8.2-isz-fcs-orient`** (`11f7ebe`): RCD 5×5 diagonal interpolation, luma-invariant chroma FCS, and auto sensor/device orientation rotation.
- **`v0.8.3-highlight-magenta-fix`** (`eb0bbf6`): Stage 2 `uFxp_16` highlight ceiling fallback (`ks_safe`) and Stage 3 pre-LSC highlight magenta guard (`[TEST 13a–13c]`).

## [0.6.0-phase3a - 0.7.1-phase3b-ux] - 2026-12-22

### Added
- **`v0.6.0-phase3a`** (`01c93d3`): `engine/api/raw_pipe_api.{h,cpp}` C ABI, in-memory `uint16` OpenCL upload, `DngCreator` memory patching, and standalone `com.sm8650.openisp` MVP app (`reports/phase3a-app-mvp-verification.md`).
- **`v0.7.0-phase3b` & `v0.7.1-phase3b-ux`** (`093e3d1`..`bdb796d`): HNCS-inspired Linear Display P3 + **ISO 21496-1** Gain Map Ultra HDR JPEG (`reports/phase3b-hncs-hdr-verification.md`), Pro manual exposure/AF-AE tap UX, and Dynamic `COLOR_CORRECTION_TRANSFORM`.

## [0.5.0] - 2026-12-22

### Added
- **M3c — Phase 2D End-to-End Engine Acceleration (`feat/phase2d-opencl-neon-opt`)**:
  - Zero-copy GPU pack/align (`frame_slot`/`shift_slot`), GPU `zero_float_buf`, and persistent OpenCL buffer cache (eliminated `7×96 MB` host round-trips; `upload_ms`: `573.5 → 20.5 ms`).
  - 64-thread work-group cooperative pyramid alignment (`align_pyramid_level_wg`): **`2,686 → 426.6 ms`** (`6.3×`).
  - 128-thread register-resident parallel `32×32` 2D FFT Wiener merge with precomputed `kTwiddle32` (`wiener_merge_32x32_fast`): **`6,340 → 650–893 ms`** (`7.1–9.8×`).
  - 2-slot double-buffered ION HTP pipelining (single persistent worker thread), fused `KSigma + uFxp_16` FMA, 4-thread fused `finalize_and_blend_bayer`, and parallel DNG burst load (`stage2_ms`: **`380.8 → 192.7 ms`**, `1.98×`; `pack_ms`: `97.8 → 29.5 ms`, `3.3×`).
  - Verified zero accuracy loss on Meizu 21 (`reports/phase2d_engine_optimization.md`): `Tile ION vs RAW = 0 LSB`, Stage-2 **`78.57 dB`**, OpenCL HDR+ **`63.62 dB`** (`MAE = 0.0217 DN`, `n_eff = 6.514`), E2E **`64.04 dB`**, steady-state 12MP 8-frame E2E compute **`~1.34–1.56 s`** (`6.5–7.5×` faster).
- **Phase 3 Handover Architecture Spec** (`docs/01-phase3-handover.md`): C ABI contract (`raw_pipe_api.h`), HNCS-inspired natural ISO 21496-1 HDR roadmap, SpectraLab film mode reuse plan, `untrusted_app` Day-0 gate, and copy-paste starter prompt.

## [0.4.0] - 2026-12-21

### Added
- **M3b — Phase 2C `engine/` C++17 Heterogeneous GPU+NPU Prototype & Device Verification** (`adf8748`..`9fa6c8d`):
  - Provisioned Android NDK `27.2.12479018` & CMake `3.31.6` (recorded in `manifests/sdk-versions.yml`).
  - Implemented `engine/core/` (`dng_io`, `hp3_ksigma`, `bayer_tiler`), `engine/gpu/` (`opencl_dyn`, Adreno 750 OpenCL `hdrplus_opencl` + CPU reference), `engine/npu/` (persistent QNN C API `qnn_htp_runner` with `QNN_MEM_TYPE_ION` zero-copy), `engine/cli/` (`raw_pipe_cli`), `engine/tests/test_core_cpu.cpp`, and `scripts/qnn_bench/run_phase2c_engine_bench.ps1`.
  - Cross-compiled `arm64-v8a` `raw_pipe_cli` & `libmyrawpipe.so` with zero errors; PC host tests passed (`KSigma` 8-digit parity, 12MP `GBRG` DNG round-trip `max_abs_diff = 0.000000e+00`, 32×32 FFT `1.609e-06`).
  - Fixed Adreno 750 OpenCL LLVM private-array miscompile by switching `fft2d_32x32` to pure `__local float2[32][33]` in-place butterfly with `bitrev5()`.
  - Verified on Meizu 21 (`461QYFDQ2247V`) as **non-root `shell (uid=2000)`** (`reports/phase2c_cpp_engine_prototype.md`):
    - Persistent HTP v75 (`ION_ZERO_COPY`, 63 tiles): **`94.73 ms`** (`1.503 ms/tile`, **`9.1×`** faster than `qnn-net-run` `866 ms`, `-13.0%` vs `RAW_REUSED` `108.89 ms`, bit-exact `max_abs_lsb=0`).
    - Stage-2 12MP (`--full-ai`): **`390.41 ms`**, **`78.57 dB` PSNR**, `MAE = 0.0689 DN` vs PC PyTorch FP32.
    - Adreno 750 OpenCL HDR+ (8 frames `4000×3000`): **`63.63 dB` PSNR**, `MAE = 0.0219 DN`, `n_eff = 6.514` (PC `6.51`), `merge_ms = 9,725.78 ms` (baseline for Phase 2D optimization).
    - Full E2E adaptive DNG: **`64.06 dB` PSNR**, `MAE = 0.0848 DN` vs PC reference.
- Froze `docs/data-contract.md` (`v1.0`) and refreshed `README.md` and `engine/README.md`.

## [0.3.0] - 2026-12-21

### Added
- **M3a — Phase 2A/2B `PMRID_HP3_ELD v1 W8A16` QNN HTP v75 Export & Benchmark** (`37b54ca`..`98490f2`):
  - Exported `PMRID_HP3_ELD v1` ONNX (`[1,4,256,256]`), applied `W8A16` per-channel quantization (`uFxp_16` activations), compiled to SM8650 `HTP v75` context binary (`1.76 MiB`).
  - Verified on Meizu 21 (`reports/phase2_pmrid_htp_device_benchmark.md`): **`1.070–1.089 ms/tile`** (`20.6×` faster than `NAFNet`), 12MP pure HTP compute **`~67 ms`**, **`77.55 dB`** mean linear PSNR across 4 scenes, and **100% bit-exact** Root vs non-root `shell (uid=2000)` parity.

## [0.2.0] - 2026-12-21

### Added
- **M2.2 — Phase 1 Offline Blind-Test Pipeline & ADR 0002** (`420cccc`..`361c98f`):
  - Modular linear-RAW pipeline (`research/src/`): `raw_io.py`, CUDA-accelerated `hdrplus_merge.py`, `tile_runner.py`, `develop.py`, `PMRID` & `DemosaicNet` wrappers with exact `GBRG` phase handling (`GBRG→RGGB` vertical flip, `GBRG→GRBG` 180° flip).
  - 4-scene blind test (`reports/phase1_offline_blind_test.md`) proving off-the-shelf `PMRID` oversmoothed micro-detail due to cross-sensor noise mismatch; recorded pivot to HP3 ELD calibration in `docs/adr/0002-phase1-blind-test-and-eld-calibration.md`.
- **M2.3 — `RawBurst v0.2.0` & Samsung HP3 `1.0x` ELD Noise Calibration** (`c222f77`..`916a3f1`):
  - Added 1-tap `DARK SWEEP` (`ISO 100..12800`) and `PTC SWEEP` (`ISO 100..6400`) + `gt100` scene tag to `app/raw_burst_capture/`.
  - Fixed Tukey-Lambda singularity via vectorized PPCC + 40-bin median Theil-Sen PTC regression + flicker guard + quadrature read-noise fit in `research/src/eld/calibrate_hp3_eld.py` and `noise_synth.py`.
  - Quarantined textured-wall first PTC sweep (`20261221_1710*`) and produced `manifests/hp3_eld_noise_profile_1.0x.json` & `reports/phase1_eld_calibration_1.0x.png`: `K(ISO) = 1.358e-4 * ISO - 0.0008 DN/e-` (`R² = 0.999992`, ~30% higher than factory DNG `NoiseProfile`), quadrature read noise `pre=1.450 e- / post=0.893 DN`, `sigma_row=0.041–0.162 DN`, `tukey_lambda=0.094`.
- **M2.4 — `PMRID_HP3_ELD v1` Fine-Tune & 4-Scene Blind Test PASS** (`fd60bdd`, `docs/adr/0003-pmrid-hp3-eld-v1-selection.md`):
  - Built lossless float32 `HDR+`-merged clean GT cache from 7 qualified `gt100` bursts (6 train + 1 val, `ISO_eff = 51.5–87.9`, excluding 3 backlit screen captures) via `research/src/eld/prepare_clean_gt.py`.
  - Fine-tuned `PMRID` on local RTX 3060 Laptop 6GB AMP (`152.5 s`, peak `518.9 MiB`, `L1 + 0.25 * MultiScaleGradientL1`, `ISO ∈ [400, 8000]`, `N_eff ∈ [1.0, 7.5]`): `val_psnr` improved **`56.87 → 58.84 dB` (`+1.97 dB`)**, `val_loss` **`-21.1%`**.
  - 4-scene 200% blind test (`reports/phase1_eld_v1_blind_test.md`): **`+1.42..+3.50 dB`** shadow noise reduction over `HDR+ Phys` while retaining **`0.956–0.991`** detail gradient ratio (adaptive `α`: **`0.961–0.992`**) vs off-the-shelf `PMRID`'s `0.849–0.935`, zero color cast/seams/hallucinations.

## [0.1.0] - 2026-12-21

### Added
- **M0 — Repository Baseline & Governance** (`d48d574`):
  - Monorepo skeleton (`docs/`, `scripts/`, `research/`, `engine/`, `app/`, `third_party/`, `manifests/`, `reports/`, `local_data/`).
  - Archived handover baseline at `docs/00-handover-baseline.md`, device safety & 5 engineering pitfalls in `AGENTS.md`, and ADR 0001.
  - Strict `.gitignore` (zero RAW/DNG/weights/binaries/SDK/keystore leaks) and `.gitattributes` (enforced LF line endings).
- **M1 — Phase 0 Hardware & HTP v75 Gate PASS** (`ae72c6e`..`bbc854c`):
  - Read-only device probe scripts (`scripts/phase0_probe/`) and Meizu 21 report (`reports/phase0_device_probe.md`).
  - Pinned QAIRT `2.53.0.261127` SDK (`manifests/sdk-versions.yml`) and verified `qnn-platform-validator` 3/3 PASS (HTP v75 root & non-root `shell`, Adreno 750 GPU).
  - Compiled `NAFNet-DeNoise (W8A16)` native QNN DLC to SM8650 `HTP v75` context binary (`117.3 MiB`, `socModel=57`, `dspArch=75`) and benchmarked on Meizu 21 (`22.22 ms/tile` HTP compute, `23.59 ms` RPC+QNN, `192 tiles ≈ 12.6 MP` in `7.03 s`, `+6.93 dB` PSNR gain, bit-exact root vs non-root parity).
- **M2.1 — RawBurst Capture `v0.1.1` & Verified 4-Scene Dataset** (`bdfd91e`..`79e2241`):
  - Standalone pure-Camera2 zero-processing locked RAW burst Android app (`app/raw_burst_capture/`, `com.sm8650.rawburst v0.1.1`) eliminating filename race condition.
  - PC-side pull and scientific DNG verifier (`scripts/data_capture/`).
  - Verified 4 formal 8-frame bursts (`night`, `isz21`, `indoor`, `backlit` — 32/32 frames PASS, `CFA=GBRG`, exposure drift ≤ `0.13%`, `0` duplicates, confirmed native `2.0× ISZ` at `2.1×` request) plus AGC 9.6 reference pairs (`manifests/phase1_dataset_inventory.yml`, `docs/data-contract.md`).
