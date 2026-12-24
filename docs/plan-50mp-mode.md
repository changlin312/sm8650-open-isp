# 50MP（48MP `8000×6000`）高像素拍照模式实施规划

> **基线版本**：`main = 3fb3b7f`（Q1–Q4 + Stage 3 Edge-Aware Tone & 2.3 EV Physical Ultra HDR 已合并）  
> **目标设备**：魅族 21（SM8650 `pineapple`, ADB `461QYFDQ2247V`, 三星 HP3 主摄 Cam 0）  
> **执行原则**：本文档为 50MP 模式的唯一执行蓝图，按 **M0 → M1 → M2 → M3 → M4** 顺序逐阶段推进；每阶段必须满足量化门禁（Go / No-Go）后才可进入下一阶段。

---

## 1. 安全红线与设计约束（严格继承 `AGENTS.md`）

1. **设备红线**：严禁触碰 `mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo`、底层分区、`/sdcard/DCIM/Camera/` 与 `AGC 9.6`；独立包名 `com.sm8650.openisp`，产物仅写入 `/sdcard/DCIM/SM8650OpenISP/`。
2. **算法与量化红线**：RAW 域 NPU 严禁全 INT8（必须 `W8A16`/`FP16`）；Bayer 切块与 Stage 3 分条带坐标必须严格 **偶数对齐**（防止 `GBRG` 错位）；严禁引入 GAN/Diffusion 生成式超分；保留 Stage 2 亮度自适应残差混合（防塑料感）。
3. **仓库规范**：大文件（50MP `.dng` / `.raw` / `.bin` / `.apk`）一律放 `local_data/`，严禁入库；所有源码/文档强制 `LF` 换行；按阶段切分支并使用 Conventional Commits 提交。

---

## 2. 硬件前提与产品定位

### 2.1 已核验硬件能力（来自 `reports/phase0_device_probe.md` & `dumpsys media.camera`）

| 项目 | Cam 0（HP3 主摄）实测能力 |
| :--- | :--- |
| Camera2 高像素能力 | `ULTRA_HIGH_RESOLUTION_SENSOR`（Android 12+ 标准 API，无需私有 Vendor Tag） |
| MaxRes RAW 流 | `RAW_SENSOR` / `RAW10` / `RAW_PRIVATE` **`8000×6000`**（48MP，厂商标称 50MP 档） |
| Active / Pixel Array (MaxRes) | `activeArraySizeMaximumResolution = [16, 16, 8000, 6000]`，`pixelArraySizeMaximumResolution = 8032×6032` |
| 传感器合并模式 | `binningFactor = [2, 2]`（200MP 4-in-1 → 50MP，单像素等效面积为 12MP 16-in-1 的 1/4） |
| 静态 CFA / 位深 | 12MP 下为 `GBRG`，10-bit `WhiteLevel = 1023`，`BlackLevel ≈ 64`（50MP 实际排列需在 **M0** 实测确认） |

### 2.2 产品定位与默认规格

- **适用场景**：光线良好的日光/室外大场景、建筑细节、风光裁切（**不替代** 12MP 夜景多帧，低光自动提示或允许用户切回 12MP）。
- **相机范围**：仅限 **后置主摄 Cam 0 (`1.0×`)**；切换至 `0.7×`（超广角 Cam 3）、`2.0× ISZ` 或前摄时自动退出 50MP 回到 12MP。
- **默认连拍帧数**：**4 帧**（日光下 `N_eff ≈ 3.2–3.7` 足以压平 4-in-1 噪声并控制 RAM 与快门时间；Pro 参数允许调节 `1 / 4 / 6` 帧，上限锁定 `6` 帧防 OOM）。
- **输出规格**：
  - **Ultra HDR JPEG**：`8000×6000` Display P3 SDR Base + `2000×1500`（1/4 尺寸）ISO 21496-1 Gain Map（默认 `2.3 EV` headroom）；
  - **可选 16-bit 线性 DNG**：完整 `8000×6000` Stage 2 输出（通过内存 `DngCreator` 模板回填）。

---

## 3. 内存与耗时预算（为何必须做 Stage 3 分条带）

| 阶段 / 缓冲区 | 12MP (`4000×3000`, 8 帧) | 50MP 朴素整图 (`8000×6000`, 4 帧) | **50MP 优化方案（本规划目标）** |
| :--- | :---: | :---: | :---: |
| Camera2 RAW 缓冲池 | `8 × 24 MB = 192 MB` | `4 × 96 MB = 384 MB` | **4 帧紧凑直传 = `384 MB`**（拍完即 `close()` Image，队列上限 1 组 50MP） |
| Stage 1 GPU (OpenCL HDR+) | `~260 MB` VRAM | `~750 MB` | **4 帧 + 关闭 Sub-pixel MFSR**（物理 50MP 无需亚像素超分），预计 `~1.0–1.5 s` |
| Stage 2 NPU (HTP v75 W8A16) | 63 tiles · `~91 ms` | 252 tiles · `~360 ms` | **直接复用 `PMRID_HP3_ISZ_v1`**（`ION_ZERO_COPY` 2-slot 复用，额外内存 `0 MB`），`~360 ms` |
| Stage 3 CPU (RCD + HDR) | 整图 `float32` `~350 MB` | 整图 `float32` **`~1.4–1.8 GB`（高危 OOM）** | **512 行条带（Strip）分段显影 + 全局低分辨率分析场**，Stage 3 峰值 **`< 180 MB`** |
| 输出 `RGBA8` + `GainMap R8` | `48 MB + 3 MB` | `192 MB + 12 MB` | **`192 MB` (`RGBA8`) + `3 MB` (`1/4` 尺寸 `2000×1500` GainMap)**，复用外部缓冲零拷贝 |
| **稳态端到端预计耗时** | `~1.4–1.8 s` | — | **`~3.0–4.5 s`**（后台异步出图，不阻塞取景器） |

---

## 4. 分阶段执行路线（M0 → M4）

### M0 — 真机 `8000×6000` RAW 门禁探针（Go / No-Go 验证）

> **目标**：用最小改动在魅族 21 真机抓 1 组 `8000×6000` RAW，彻底消除所有硬件/HAL 未知风险后再动大规模代码。

- **分支**：`feat/50mp-m0-probe`
- **任务清单**：
  1. 在 `Camera2Controller`（或最小探针分支）中测试 `SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION` + `8000×6000` `RAW_SENSOR` 取流：
     - 验证方案 1（首选）：单 Session 混配（`DEFAULT` 预览 + `MAXIMUM_RESOLUTION` RAW 拍照 Request）；
     - 若 HAL 拒绝方案 1，立即验证方案 2：切 50MP 时重建 `MAXIMUM_RESOLUTION` 专用 Session。
  2. 实测连续抓取 4 帧 `8000×6000` RAW 的帧间隔（FPS）、AE/AF 锁稳耗时与总抓拍时间。
  3. 将 1 帧原始 `8000×6000` RAW 拉回 PC（存 `local_data/raw_datasets/hp3_50mp_probe/`），运行 Python 诊断脚本核验：
     - **CFA 排列真相**：是片上 Remosaic 后的标准 **`GBRG` Bayer**（**Branch A**），还是未解编的 **2×2 Quad Bayer**（**Branch B**）；
     - 实际 `BlackLevel`、`WhiteLevel`、`rowStride`、`LensShadingMap` 尺寸与 `NoiseProfile` 元数据；
     - 噪声空间相关性 $\rho$ 与 `2.0× ISZ` 对比，确认是否可直接复用 `PMRID_HP3_ISZ_v1`。
- **验收门禁**：
  - 成功抓取完整 `8000×6000` 无坏行 RAW 且连续 4 帧无丢帧/崩溃；
  - 明确判定 **Branch A（标准 Bayer）** 或 **Branch B（Quad Bayer）**；
  - 产出简报 `reports/50mp_m0_probe.md`。

---

### M1 — Stage 3 低内存分条带显影（Strip-Based Develop）与 `1/4` GainMap

> **目标**：先打通引擎核心内存瓶颈，使 `engine/develop/` 能在 `< 200 MB` 峰值内存下处理任意分辨率（`4000×3000` & `8000×6000`），且 12MP 画质 **Bit-Exact / 零退化**。

- **分支**：`feat/50mp-m1-stage3-strip`
- **关键改动**：
  1. [`engine/develop/hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp) & [`engine/develop/rcd_demosaic.cpp`](../engine/develop/rcd_demosaic.cpp)：
     - **Pass 0（全图轻量分析）**：直接从 `bayer_01` 稀疏下采样构建 Stage 3 的全局低分辨率亮度场（64×48 网格，双边边缘保持滤波 + `cell_peaks` 99.5% 分位 `ratio_max` + 黑位锚点），内存 `< 1 MB`；
     - **Pass 1（条带化显影）**：按 `STRIP_H = 512` 行（**必须为 4 的倍数**，偶数 Bayer 对齐 + 上下各 `PAD = 16` 行重叠，覆盖 RCD 5×5 + Defringe 邻域）逐条带执行：`LSC → RCD Demosaic → Highlight-Preserving WB → Defringe → CCM (Display P3) → HNCS Tone + Edge-Aware Shadow Lift → 旋转写入目标 RGBA8 与 GainMap R8`。
     - **GainMap 分辨率自适应**：当 `max(W, H) > 4500` 时自动使用 `1/4` 降采样（`8000×6000 → 2000×1500`，仅 `3 MB`），12MP 保持 `1/2`（`2000×1500`）不变。
  2. **若 M0 判定为 Branch B（Quad Bayer）**：在此阶段同步在 `engine/gpu/` 增加 OpenCL `remosaic_qbc_to_bayer` 核函数（方向梯度插值 2×2 QBC → 标准 `GBRG`），并补充单测。
  3. [`engine/tests/test_core_cpu.cpp`](../engine/tests/test_core_cpu.cpp)：
     - 新增 **`[TEST 17]`（Strip vs Full 数值一致性 & 接缝零误差校验）**：在 12MP 合成图上验证条带拼接边界 `max_seam_diff == 0`、与原全图结果 `PSNR > 70 dB`；
     - 新增 **`[TEST 18]`（`8000×6000` 50MP 合成图端到端显影与峰值 RSS 压测）**：在 SM8650 真机实测 Stage 3 50MP 耗时与内存。
- **验收门禁**：
  - SM8650 真机 `test_core_cpu` **18/18 PASS**；
  - 50MP Stage 3 条带拼接零接缝（`seam == 0`），Stage 3 自身峰值内存 `< 200 MB`，耗时 `< 2.5 s`。

---

### M2 — Stage 1 OpenCL + Stage 2 NPU 50MP 适配与引擎压测

> **目标**：确保 `raw_pipe_process_burst()` 在 `8000×6000 × 4 帧` 下稳定运行、无 OpenCL 越界、无显存/ION 泄露，NPU 自动路由至 `PMRID_HP3_ISZ_v1`。

- **分支**：`feat/50mp-m2-engine-50mp`
- **关键改动**：
  1. [`engine/api/raw_pipe_api.h`](../engine/api/raw_pipe_api.h) & [`engine/api/raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)：
     - 在 `PipelineConfig` 新增 `int32_t high_res_mode;`（`0 = 12MP`, `1 = 50MP`）；
     - 当 `high_res_mode == 1` 时：
       - Stage 1 OpenCL 自动关闭 `enable_subpixel_mfsr`（避免 50MP 下无意义的 4× 亚像素 FFT 内存与耗时开销），使用标准多帧对齐 + Wiener 融合；
       - Stage 2 NPU 自动选用 **`PMRID_HP3_ISZ_v1`** 上下文与 `2.0× ISZ` 噪声曲线（按实测 `N_eff` 折算 `sigma`），如 M0 实测有显著增益偏差则在 M4 补专属 50MP Profile。
  2. [`engine/gpu/hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp)：
     - 核查动态分辨率切换（12MP ↔ 50MP）时 OpenCL buffer 重分配与释放逻辑，防止旧尺寸 buffer 泄露或越界；
     - 确保 50MP 用完后切回 12MP 时，及时释放大尺寸临时 GPU buffer，避免常驻占用 600+ MB 显存。
  3. 端侧 CLI 压测（`raw_pipe_cli`）：用 M0 抓到的真实 4 帧 `8000×6000` RAW 在 SM8650 真机跑完整 Stage 1 + 2 + 3，记录各阶段精确耗时、峰值 RSS、DNG/JPEG 视觉画质。
- **验收门禁**：
  - 真机 `raw_pipe_cli` 连续跑 3 次 `8000×6000 × 4 帧` 无崩溃、无内存增长；
  - 12MP ↔ 50MP 交替执行无异常；
  - 端到端总算力耗时 `< 4.5 s`（目标 `3.0–4.0 s`）。

---

### M3 — App 层 50MP 模式接入（Camera2 + 队列保护 + UI）

> **目标**：在 `com.sm8650.openisp` 中提供平滑、防 OOM 的 `12MP / 50MP` 拍照体验。

- **分支**：`feat/50mp-m3-app-50mp`
- **关键改动**：
  1. [`app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java`](../app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)：
     - 依据 M0 结论实现 `setHighRes50Mp(boolean enabled)`（管理 `8000×6000` `RAW_SENSOR` ImageReader 与 `SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION`）；
     - 改造 `rawBufPool`：12MP 缓冲池与 50MP 缓冲池隔离管理，退出 50MP 模式时立即清空并释放 50MP DirectByteBuffer（不长期占着 `384 MB`）；
     - 50MP 下自动沿用 Auto-ETTR（日光下保护高光不溢出），默认抓 `4` 帧；
     - `DngCreator` 模板兼容 50MP `CaptureResult` 与 `8000×6000` Image。
  2. `CaptureQueue` / `BurstJob` / JNI 桥接：
     - 50MP 在途任务并发数严格限制为 **`1`**（前一张 50MP 正在合成时，快门显示“50MP 处理中”防止双份 50MP 叠加 OOM）；
     - 外部复用缓冲（`ext_rgba8_out` / `ext_gainmap_out`）按需分配并在 50MP 任务完成后释放。
  3. [`app/openisp/src/com/sm8650/openisp/ui/MainActivity.java`](../app/openisp/src/com/sm8650/openisp/ui/MainActivity.java)：
     - 顶部参数条增加 **`12M / 50M`** 切换芯片（仅在主摄 `1.0×` 启用；切换焦段或镜头时自动灰化/回退至 `12M`）；
     - 开启 `50M` 时，帧数默认联动为 `4F`（支持用户手动调 `1F / 4F / 6F`），EXIF/文件名添加 `_50MP` 标识方便与 12MP 对比。
- **验收门禁**：
  - 真机 APK 连续实拍 5 张 50MP（含 Ultra HDR JPEG 与 16-bit DNG），零崩溃、零 ANR、相册正常触发 Ultra HDR 高亮显示；
  - 反复切换 `12M ↔ 50M` 及 `0.7× / 1.0× / 2.0×`，预览无黑屏卡死，内存回落正常。

---

### M4 — 50MP 专属画质精校与实拍报告（可选增强）

> **目标**：在 M3 稳定可用后，根据实拍样张决定是否做画质精校。

- **分支**：`feat/50mp-m4-iq-tuning`
- **按需执行项**：
  1. **50MP 专属 ELD 噪声标定**：若 M3 实拍在暗部/高 ISO 发现 `PMRID_HP3_ISZ_v1` 噪声参数略有欠磨或过磨，采一组 50MP 暗场/灰卡标定 `manifests/hp3_eld_noise_profile_50mp.json`。
  2. **50MP 锐化/微反差微调**：检查 50MP 物理分辨率下的高光紫边（Defringe）半径与暗部微反差强度是否需要按分辨率微调。
  3. **归档报告**：输出 `reports/50mp_mode_verification.md`（含 12MP vs 50MP 同场景 100% 裁切解析力、耗时、内存与 Ultra HDR GainMap 验证结果）。

---

## 5. 风险清单与应对预案

| 风险点 | 触发条件 | 应对预案 |
| :--- | :--- | :--- |
| **HAL 吐出 Quad Bayer 而非标准 Bayer** | M0 频谱/色块自检发现 2×2 同色块 | 自动启用 **Branch B**：在 M1 增加 OpenCL 方向梯度 Remosaic 核（预计额外耗时 `~80–120 ms`） |
| **混血 ROM 不支持同 Session 混跑 MaxRes** | M0 `createCaptureSession` 报错 | 采用切 `50M` 时重建 MaxRes Session（切换耗时约 `200–300 ms`，完全可接受） |
| **Android LMK / OOM 杀后台** | 连续连拍或 50MP + DNG 同时在途 | 强制 50MP 在途队列上限 `1`、Stage 3 分条带 `< 180 MB`、退出 50MP 立即释放 GPU/Java 大缓冲 |
| **`android.graphics.Bitmap` 48MP 限制** | `Bitmap.createBitmap(8000, 6000, ARGB_8888)` 占 `192 MB` Java/Native 堆 | 编码完 JPEG 后立即 `bitmap.recycle()`，并验证 `Bitmap.compress()` + `Gainmap` 在 `8000×6000` 下的兼容性；若硬件编码器有限制则切 `libjpeg-turbo` / `libultrahdr` 兜底 |
| **50MP 进光量/手抖模糊** | 4 帧总曝光窗口较长 | 50MP 默认在 `ISO > 1600` 时在 UI 提示“暗光建议切回 12MP”，快门保持自动防抖上限 |

---

## 6. 执行里程碑总览

| 里程碑 | 核心交付物 | 门禁关键字 |
| :--- | :--- | :--- |
| **M0** | 真机 `8000×6000` RAW 探针 + `reports/50mp_m0_probe.md` | Session 模式确定 + Bayer/QBC 判定 + 4 帧实测 |
| **M1** | Stage 3 分条带显影 + `1/4` GainMap + `[TEST 17/18]` | `18/18 PASS` + `seam == 0` + RSS `< 200 MB` |
| **M2** | `raw_pipe` 50MP 路由（关 MFSR + 复用 ISZ NPU）+ CLI 压测 | 3 次连跑零泄露 + 端到端 `< 4.5 s` |
| **M3** | App `12M/50M` 切换 + Camera2 MaxRes + 单并发防 OOM + APK | 5 连拍零崩溃 + Ultra HDR & DNG 正常 |
| **M4** | （按需）50MP 噪声标定 + `reports/50mp_mode_verification.md` | 12MP vs 50MP 实拍画质验收 |
