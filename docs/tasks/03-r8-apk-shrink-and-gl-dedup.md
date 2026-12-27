# T03 — APK R8 体积瘦身、GL 管线去重 / Color Science v4.0 严格对齐与 A/V 时钟统一

> **运行环境**：纯 PC 编译验证（Gradle `assembleRelease` + `apkanalyzer`/ZIP 校验），真机最终验收归入 T04  
> **建议分支**：从 `perf/s1-s2-pipeline-ultrahdr` 切出 `refactor/s3-r8-gl-unify-avsync`

---

## 1. 任务背景

全仓库体检在 Android 侧识别出 4 块高价值技术债（均无需连接手机即可完成编码与编译验证）：

1. **APK 体积臃肿（`39.27 MB` 中 `25.85 MB` 为未压缩 DEX，占 65.3%）**：
   - [app/openisp/build.gradle.kts](../../app/openisp/build.gradle.kts) 设置了 `isMinifyEnabled = false` 且无 `isShrinkResources`、`proguard-rules.pro`；开启 R8 后预计可压缩至 **`~15–20 MB`**。
2. **GL 管线与控制器 74.7% 代码重复 + 残留死代码**：
   - `LiveVideoGlPipeline.java`（1,109 行）与 `RawVideoGlPipeline.java`（1,053 行）有 **808 行完全一致**；两者均仍编译已废弃的 `progPass3` shader 并申请空 `hlgOutTex` 句柄；
   - `RawVideoGlPipeline` 在待机预览（未开录）时仍跑满全分辨率 `3848×2888 → 3840×2880`（`~253 MB/帧` DRAM），可复用 `LiveVideoGlPipeline` 已验证的半分辨率 `halfResDemosaic` 预览路径大幅降低待机发热。
3. **Color Science v4.0 三端漂移**：
   - `RawColorScience.java` 缺失人脸 `hasFace` 自然白平衡阻尼（`0.72×`）；
   - `RawVideoRecorderController.java` 仅读取 `COLOR_CORRECTION_GAINS`，未优先读取 `SENSOR_NEUTRAL_COLOR_POINT`；
   - `LiveVideoGlPipeline` / `RawVideoGlPipeline` 缺失 Stage-3 的植被分离（`g > 1.06*r`）、中间调饱和度提升弱 `4×`、木纹与青蓝亮度门控在 HLG 线性域略偏宽；
   - `MainActivity.java:322–418` `onNewIntent()` 仍在 UI 线程同步调用 `stop()/start()` 且未同步 `vibrance`。
4. **三录像模式 A/V PTS 同步漂移**：
   - 魅族 21 探针已确认**全镜头 `SENSOR_INFO_TIMESTAMP_SOURCE = REALTIME`**（与 `SystemClock.elapsedRealtimeNanos()` 同属 `CLOCK_BOOTTIME` 域）；
   - 当前 Mode 1（快速视频）存在 `~100–350 ms` 固定音画偏移，且 Mode 1/2/3 在 `audioEncoder.dequeueInputBuffer` 超时丢帧时均未推进 `totalSamples`，长录会累积漂移。

---

## 2. 具体要做的事情

1. **开启 R8 与资源裁剪**：
   - 新增 `app/openisp/proguard-rules.pro`：严格 keep `com.sm8650.openisp.jni.RawPipeNative` 全方法、`mochi-compose` / Compose / Kotlin 反射与 Parcelable/Serializable 类；
   - 在 [app/openisp/build.gradle.kts](../../app/openisp/build.gradle.kts) 的 `release` 中启用 `isMinifyEnabled = true` 与 `isShrinkResources = true`，编译验证无缺失类与警告，记录 APK 体积变化。
2. **清理死 Pass 3、给 RAW 视频加待机半分辨率预览，并抽离共享 GL Color Science 常量**：
   - 删除 `LiveVideoGlPipeline` 与 `RawVideoGlPipeline` 中的死 `progPass3`、`hlgOutTex` 与未使用 FBO；
   - 将 `PASS2_DEVELOP_HLG_FRAG` 公共着色器与 Color Science v4.0 参数收口到统一常量类（如 `GlColorScienceShaders.java`），补齐 `hasFace` 阻尼、植被分离与 `RawVideo` 的 `SENSOR_NEUTRAL_COLOR_POINT` 优先读取；
   - 为 `RawVideoGlPipeline` 增加 `!recordingActive` 时的半分辨率 2×2 预览模式（与拍照预览同构），降低开录前待机功耗。
3. **统一三录像模式 A/V `CLOCK_BOOTTIME` 同步与健壮退出**：
   - 在 `VideoRecorderController`、`RawVideoRecorderController`、`LivePhotoController` 中以统一 `sessionStartPtsUs`（基于 `CLOCK_BOOTTIME`）对齐音视频首帧 PTS；
   - 当 `audioEncoder.dequeueInputBuffer` 返回 `< 0` 丢弃 PCM 时，仍然推进 `totalSamples += readSamples`，根治长录累积漂移；
   - 给 `videoDrainLoop` / `audioDrainLoop` 加上 EOS 超时保护上限（如 500 ms），避免 `stop()` 死等超时后并发释放 `MediaCodec`；
   - 将 `MainActivity.onNewIntent()` 的 `stop()/start()` 迁移至 `modeSwitchExecutor` + `modeSwitchGen` 并同步 `vibrance`。
4. **文档与仓库卫生同步**：
   - 补全 `docs/adr/README.md` 缺失的 `0003` 索引；更新 `reports/README.md` 索引；将 `third_party/README.md` 补录 `libjpeg-turbo 3.1.0`、`libultrahdr v1.4.0`、`mochi-compose`。

---

## 3. 验收门禁（Done Definition）

- [ ] `powershell -ExecutionPolicy Bypass -File app/openisp/build_and_install.ps1` 编译通过，无 R8 报错；
- [ ] 产出的 `sm8650-openisp.apk` 体积明显下降（目标 `< 22 MB`），DEX 占比大幅缩小；
- [ ] `MainActivity.onNewIntent()` 不再在主线程阻塞；
- [ ] 三录像模式音画同步统一至 `CLOCK_BOOTTIME`，丢帧不漂移；
- [ ] 代码变更干净提交至分支，无大文件入库。
