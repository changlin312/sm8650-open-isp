# T04 — 魅族 21 复插后 `v1.7.0-s1-s2` 真机门禁验收与合并 `main`

> **运行环境**：需要连接 **魅族 21（`461QYFDQ2247V`）**  
> **目标分支**：`perf/s1-s2-pipeline-ultrahdr`（当前 HEAD `f93925e`）  
> **已预编译成品**：`local_data/outputs/openisp_build/sm8650-openisp.apk`（`39.27 MB`, `v1.7.0-s1-s2`, `versionCode=9`）

---

## 1. 任务背景

在手机拔出期间，已在 `perf/s1-s2-pipeline-ultrahdr` 分支完成并编译通过以下重大改进（尚未上机实测）：

1. **S1 拍照零算法提速包**：
   - `MFSR 1.5x ∥ Stage-2 HTP` 异步并行（`clFlush` + `finish_mfsr_async`，预计隐藏 `~190 ms`）；
   - HTP 功耗预投票 + `RPC_POLLING_TIME=9999/0`；
   - `s3_develop_hncs_hdr` 融合 4×4 Catmull-Rom（通过 `__local ushort4 rcd_smem[18][18]` 消除 `s3_catmull_1_5x` 与 **648 MB** DRAM 往返）；
   - 竖拍 `rot=90/270` 块内合并写转置（消除 16–32× 写放大）；
   - GPU 路径跳过 12MP CPU LSC（省 **96 MB** CPU 流量）。
2. **S2 原生 `libultrahdr` + 并行 `libjpeg-turbo` NEON + GPU `YUV420` + 1/4 GainMap + EXIF**：
   - GPU 直出 Planar BT.601 `YUV420` + **1/4 分辨率 GainMap**（27MP 读回 `114.8 MB → 42.2 MB`，`-63.3%`）；
   - 原生 2 线程并行编码 + 完整 `APP1 EXIF` + `Display P3 ICC` + `ISO 21496-1 + XMP + MPF` + `<0.5 ms` 原生 `192×192` 缩略图，目标将 `jpg_ms` 从 `450–572 ms` 压至 **`~100–160 ms`**；
   - `libmyrawpipe.so` 体积从 `5.45 MB` 降至 `3.49 MB`（`-march=armv8.2-a+fp16+dotprod -Wl,--gc-sections -Wl,--strip-debug`）。
3. **画质与体验修复**：
   - Live Photo 动态视频接入与静态封面同源的 `resolveGlobalRoiExposureScaleRaw10()`（解决台灯等高反差场景视频偏暗、封面偏亮的断层）；
   - Stage-2 分块局部 `N_eff` K-Sigma（解决运动暗部噪声方差被低估 `5.4×`）。

---

## 2. 具体验收步骤（严格使用 `-s 461QYFDQ2247V`）

1. **ARM64 单元测试门禁**：
   ```powershell
   adb -s 461QYFDQ2247V push local_data/build_android_arm64/test_core_cpu /data/local/tmp/sm8650_openisp/test_core_cpu
   adb -s 461QYFDQ2247V shell "cd /data/local/tmp/sm8650_openisp && chmod +x test_core_cpu && ./test_core_cpu"
   ```
   - 要求：**24/24 PASS**。
2. **安装 APK 并验证冷启自检 + OpenCL 缓存**：
   ```powershell
   adb -s 461QYFDQ2247V install -r local_data/outputs/openisp_build/sm8650-openisp.apk
   adb -s 461QYFDQ2247V logcat -c
   adb -s 461QYFDQ2247V shell am start -n com.sm8650.openisp/.ui.MainActivity
   ```
   - 检查 logcat：`SELF_TEST=PASS`、`opencl_ok=1`、`npu_ok=1 mem=ION_ZERO_COPY`、OpenCL 新内核（含融合 Catmull + YUV420）编译成功并落盘缓存、无任何 `CL_BUILD_PROGRAM_FAILURE` 或崩溃。
3. **27MP 8 帧 Ultra HDR 拍照实测（横拍 `rot=0` + 竖拍 `rot=90/270`）**：
   - 记录 `OPENISP_SHOT_DONE` 中的关键指标并与 `v1.6.0` 基线（`engine_total=1665 ms`, `s3_dev=430 ms`, `mfsr15=205 ms`, `s2_wall=196 ms`, `jpg_ms=450–572 ms`）对比：
     - `MFSR 1.5x async overlapped with Stage-2 (tail wait=...)`
     - `s2_npu`（验证 `RPC_POLLING_TIME=9999` 收益）
     - `s3_dev`（验证 Catmull 融合 + 竖拍转置 + 去 CPU LSC 收益）
     - `jpg_ms`、`yuv=true`、`gm=1500x1125`、`verified_gm=true`
   - **视觉与 EXIF 核验**：拉取生成的 27MP Ultra HDR JPEG 至 `local_data/tmp/`，检查：
     - 竖拍与横拍画面方向、色彩（Display P3）、GainMap 对齐 100% 正常（无花屏/条纹/色度错位）；
     - EXIF 字段完整（`Make`、`Model`、`ISO`、`ExposureTime`、`DateTimeOriginal`、`Orientation=1`）；
     - ColorOS 相册与 Google Photos 均正常触发 Ultra HDR 高光提亮。
4. **Live Photo 曝光一致性与运动暗部验证**：
   - 在高反差场景（如室内台灯/显示器旁暗桌面）拍摄实况照片，确认视频部分与静态封面亮度自然一致、总文件 `< 10 MB`、`30.0 fps` 无掉帧、ColorOS 相册正常播放动图且高光提亮正常。
5. **内存 RSS/PSS 与温升补测（补齐审计盲区）**：
   - 分别在拍照待机、27MP 连拍后、实况模式、4:3 Open Gate 录像 3 分钟时记录 `adb -s 461QYFDQ2247V shell dumpsys meminfo com.sm8650.openisp` 与 `/sys/class/thermal/thermal_zone*/temp`。
6. **产出报告与合入 `main`**：
   - 撰写 `reports/v1_7_0_s1_s2_verification.md`，更新 `README.md` 与 `CHANGELOG.md`，确认全项 PASS 后 fast-forward 合并回 `main`。

---

## 3. 验收门禁（Done Definition）

- [ ] ARM64 `test_core_cpu` 24/24 PASS，`SELF_TEST=PASS`；
- [ ] 27MP 8 帧 `engine_total` 明显低于 `1.66s`（目标 `~1.15–1.30s`），`jpg_ms` 明显低于 `450 ms`（目标 `~100–160 ms`），`verified_gm=true`；
- [ ] 默认 Ultra HDR 照片完整携带 EXIF，横竖拍色彩与 GainMap 零错位；
- [ ] Live Photo 高反差场景下动态视频与静态封面曝光一致；
- [ ] 产出 `reports/v1_7_0_s1_s2_verification.md` 并干净合并回 `main`。
