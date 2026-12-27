# T00 附录 — 全仓库体检报告与已完成基线速查

> 本文件作为跨智能体交接索引，记录 `2026-12-27` 深度体检后**已经完成并提交**的工作，避免后续智能体重复劳动。

## 已完成里程碑

1. **`main @ 03de8a4`（`v1.6.1-hardened`，已合并回 `main` 且真机验证 `24/24` 单测 + `SELF_TEST=PASS`）**：
   - 修复 `Raw10RingPool` 忽视 `refCount` 原生 UAF、`RawVideoRecorderController` 缺 `IllegalStateException` 捕获、`CaptureQueue`/`Camera2Controller` 原生 `malloc` 泄漏与连拍溢出死锁、`VideoRecorderController` 切回黑屏、`LivePhotoController` 连按背压绕过、`MainActivity` `RECORD_AUDIO` 权限回调误报与 `Bitmap.recycle()` 竞态、`CameraScreen` 空闲态 60/120Hz LED 动画空转；
   - 修复 `hdrplus_kernels.cl.h` MFSR 光流坐标偏移 16 px（`- 0.5f → - 1.0f`）、OpenCL 二进制缓存漏哈希 `CL_DRIVER_VERSION`/`CL_DEVICE_VERSION`、`d_s3_tmp_[6]` 别名风险、`hdr_iso21496.cpp`/`isp_stage3.cpp` `static bool init` 数据竞争、`dng_io.cpp` TIFF 越界/UB、`qnn_htp_runner.cpp` IO 契约校验与 `memRegister` 回滚、`openisp_jni.cpp` 边界校验与 `nativeFreeDirect` 指针追踪、`ANDROID_PLATFORM=android-31`。
2. **`perf/s1-s2-pipeline-ultrahdr @ f93925e`（`v1.7.0-s1-s2`，ARM64 引擎与 APK 已编译通过，待 T04 复插手机验收）**：
   - **S1**：`MFSR 1.5x ∥ Stage-2 HTP` 异步并行、HTP 功耗预投票 + `RPC_POLLING_TIME=9999/0`、竖拍 `rot=90/270` 块内合并写转置、Catmull-Rom 1.5× 融合进 `s3_develop_hncs_hdr`（-648 MB DRAM）、GPU 路径跳过 12MP CPU LSC（-96 MB）；
   - **S2**：交叉编译 `libjpeg-turbo 3.1.0` + `libultrahdr v1.4.0`（`engine/build_third_party_android.ps1`）、GPU 直出 Planar BT.601 `YUV420` + 1/4-res GainMap（27MP 读回 `114.8 → 42.2 MB`）、原生 2 线程并行编码 + 完整 Ultra HDR EXIF + `<0.5 ms` 原生缩略图、`CMakeLists.txt` `myrawpipe_obj` + `-march=armv8.2-a+fp16+dotprod -Wl,--gc-sections -Wl,--strip-debug`（`libmyrawpipe.so` `5.45 → 3.49 MB`）、修复 `LiveVideoGlPipeline` `uTexelSize` 与 `Hlg10GlPipeline` 每帧堆分配；
   - **Live Photo 曝光对齐**：`RawColorScience.resolveGlobalRoiExposureScaleRaw10()` 对齐静态封面 `GLOBAL_ROI` 测光；
   - **Stage-2 分块局部 `N_eff` K-Sigma** + **`PMRID-HP3-v2`** 架构/训练脚本与 `3.91 MiB` SM8650 HTP v75 `.bin` 编译打通。
3. **只读硬件探针已固化结论（`local_data/tmp/dumpsys_media_camera_20261227.txt`）**：
   - 全镜头 RAW10/RAW_SENSOR 锁定 `30fps`（无 60fps RAW）；
   - 全镜头 `whiteLevel=1023`（10-bit）；
   - 全镜头 `timestampSource=REALTIME`（与 `CLOCK_BOOTTIME` 同源）；
   - `Cam 3 (0.7× UW)` `ISO 100–1600` (`4208×3120 GBRG`)；`Cam 1 (Front)` `ISO 100–1600` (`3280×2460 GRBG`)；
   - `c2.qti.hevc.encoder` 上限 `160 Mbps` / `3,916,800 blocks/s`；
   - 魅族 21 `MemTotal = 11.5 GB`，`MemAvailable ≈ 3.06 GB`，拍照待机 `TOTAL PSS = 200.2 MB` / `TOTAL RSS = 303.8 MB`。
