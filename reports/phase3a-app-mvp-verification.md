# Phase 3A 门禁验证报告 — 引擎 C ABI + 独立拍照 App (`com.sm8650.openisp`)

> **分支**：`feat/phase3a-app-mvp`（基于 `main` `v0.5.0`）  
> **真机**：魅族 21（`M2461` / SM8650 `pineapple`, ADB `461QYFDQ2247V`），ColorOS 17 `/system` + 魅族原厂 `/vendor`（Android 16）  
> **验证结论**：**PASS**（Day-0 门禁、主机单测、`1.0×` 与 `2.1× ISZ` 真机实拍全部通过，零崩溃、零安全红线触碰）

---

## 1. Day-0 门禁（`untrusted_app` Linker Namespace 验证）

在独立包名 `com.sm8650.openisp`（`android:extractNativeLibs="true"` + `<uses-native-library libOpenCL.so / libcdsprpc.so required="false"/>`）内执行 `raw_pipe_self_test()`：

| 检查项 | 实测结果 | 状态 |
| :--- | :--- | :---: |
| 进程 SELinux 上下文 | `u:r:untrusted_app_34:s0:c168,c257,c512,c768` | PASS |
| OpenCL 动态加载（`"libOpenCL.so"`） | `QUALCOMM Adreno(TM) 750 (CU=6, localMem=32KB)` | PASS |
| QNN HTP v75 Unsigned PD + FastRPC | `graph=pmrid_hp3_eld_v1_fp32`, `init_ms=190.21 ms` | PASS |
| 内存模式 | `ION_ZERO_COPY`（2-slot `rpcmem`） | PASS |
| 单 Tile 推理耗时 | `warmup_ms=3.725 ms`, **`tile_ms=1.407 ms`**, `err=none` | PASS |

---

## 2. 主机单元测试（`engine/tests/test_core_cpu.cpp`, MSYS2 `g++ -std=c++17`）

- `[TEST 1 / 1b]` `HP3NoiseProfile` + `KSigma`（`ISO=1497, N_eff=6.51`）：float32 往返误差 `1.192e-07`
- `[TEST 2]` `TileGrid(3000x4000, 512, 32)`：`padded=3392x4352`, `tiles=63`
- `[TEST 3]` `32×32` 2D FFT 往返误差：`1.609e-06`
- `[TEST 4b]` 文件 DNG 往返：`max_abs_diff = 0.000000e+00`
- `[TEST 4c]` 内存模板 DNG 回填 `write_bayer_dng_like_mem()`：`max_abs_diff = 0.000000e+00`
- `[TEST 5 / 6]` CPU HDR+ 合成与 `residual_blend_bayer`：通过
- `[TEST 7]` `uFxp_16` 量化一致性 vs `pmrid_input_night_u16.raw`：`max_lsb = 1`
- `[TEST 8]` Stage 3（`32×32` cache-tiled 90° 旋转）中灰：`24×32`, `center RGB=(124,124,124)`, `max_chroma=0`

---

## 3. 核心架构交付

- **`engine/api/raw_pipe_api.{h,cpp}`**：稳定 C ABI（`raw_pipe_create` / `raw_pipe_self_test` / `raw_pipe_process_burst` / `raw_pipe_patch_dng_mem` / `raw_pipe_free_output` / `raw_pipe_destroy`）
- **`engine/gpu/`**：`opencl_dyn.cpp` 优先解析 `"libOpenCL.so"`；新增 `pack_u16_4ch_and_luma` 核与 `HdrPlusMerger::merge_opencl_u16()`（复用 GPU `d_bayer_in_`，上传带宽减半：`24 MB` vs `48 MB/帧`）；缓冲按 `buf_max_frames_` 持久化缓存
- **`engine/core/dng_io.{h,cpp}`**：新增 `write_bayer_dng_like_mem()`，与 `write_bayer_dng_like()` 共享同一 TIFF strip 与 `BlackLevel=0 / WhiteLevel=65535` 回填实现
- **`engine/develop/isp_stage3.{h,cpp}`**：最简 Phase 3A Stage 3（可选双线性 LSC → Malvar-He-Cutler 5×5 精确绿相位 → 高光安全 WB 钳位 → DNG `ColorMatrix1` → 4096 项 sRGB LUT → `32×32` 分块旋转）
- **`engine/npu/qnn_htp_runner.cpp`**：`qnn_log_callback` 镜像输出至 `logcat` tag `OpenISP-QNN`
- **`app/openisp/`**：零 Gradle 4 层解耦拍照 App（`Camera2Controller` / `BurstJob` / `CaptureQueue` / `MainActivity` + `RawPipeNative` + `AssetExtractor`），`singleTop` 常驻 `Engine`，`MAX_IN_FLIGHT=2` 队列护栏，原子发布至 `/sdcard/DCIM/SM8650OpenISP/`

---

## 4. 真机实拍端到端耗时（8 帧 `4000×3000` `GBRG`, JPG + 16-bit DNG）

| 拍摄 | 模式 | `cl_alloc` | `upload` | `align` | `wiener` | `dl` | `s2_wall` (`npu`) | `s3_dev` | **`engine_total`** | `jpg_ms` | `dng_ms` | `n_eff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shot 1 | `1.0×` 冷态（ISO 1400） | `612.9` | `12.9` | `398.9` | `650.2` | `42.6` | `175.7` (`84.3`) | `142.6` | **`2058.4 ms`** | `310.9` | `35.7` | `6.603` |
| **Shot 2** | **`1.0×` 稳态（ISO 1378）** | **`0.0`** | **`2.3`** | **`404.1`** | **`650.0`** | **`35.8`** | **`154.4` (`86.7`)** | **`158.3`** | **`1424.6 ms`** | **`165.6`** | **`50.5`** | **`6.614`** |
| **Shot 3** | **`2.1× ISZ` 稳态（ISO 1997）** | **`0.0`** | **`2.1`** | **`443.0`** | **`651.5`** | **`41.6`** | **`160.1` (`83.6`)** | **`128.6`** | **`1444.3 ms`** | **`181.3`** | **`36.1`** | **`5.955`** |

- 稳态下 **Stage 1 + Stage 2** 仅 **`~1.27–1.32 s`**（较 CLI `v0.5.0` 的 `1.34–1.56 s` 进一步提速，归功于 `uint16` 直传与零磁盘 I/O）。
- 加上完整 **Stage 3 sRGB 显影（含 LSC + Malvar 5×5 + CCM + 90° 旋转）**，稳态总算力 **`1.42–1.44 s`**，快门抓取与内存拷贝仅 `552–593 ms`。

---

## 5. 输出文件客观校验（Python `sm8650-research`）

### JPG（`/sdcard/DCIM/SM8650OpenISP/`）

| 文件 | 尺寸 / 模式 | RGB 均值 | `p1 / p50 / p99` | EXIF `Make / Model / Orient / ISO / Exp` |
| :--- | :---: | :---: | :---: | :--- |
| `OPENISP_20261222_142337_1.0x.jpg` | `3000×4000 RGB` | `(64.8, 60.7, 52.7)` | `20.0 / 46.0 / 201.0` | `OnePlus` / `PLK110 (SM8650 OpenISP)` / `1` / `1400` / `0.04` |
| `OPENISP_20261222_142408_1.0x.jpg` | `3000×4000 RGB` | `(64.2, 60.2, 51.8)` | `20.0 / 46.0 / 200.0` | `OnePlus` / `PLK110 (SM8650 OpenISP)` / `1` / `1378` / `0.04` |
| `OPENISP_20261222_142451_2.1x.jpg` | `3000×4000 RGB` | `(68.8, 67.5, 63.6)` | `24.0 / 55.0 / 237.0` | `OnePlus` / `PLK110 (SM8650 OpenISP)` / `1` / `1997` / `0.04` |

### DNG（16-bit 无压缩线性底片）

| 文件 | 形状 / 类型 | `Comp` | `CFA` | `BlackLevel` | `WhiteLevel` | `Orient` | `min / p50 / p99 / max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OPENISP_20261222_142337_1.0x.dng` | `3000×4000 uint16` | `1` | `GBRG` (`\x01\x02\x00\x01`) | `0` | `65535` | `6` | `0 / 777 / 16631 / 65535` |
| `OPENISP_20261222_142408_1.0x.dng` | `3000×4000 uint16` | `1` | `GBRG` (`\x01\x02\x00\x01`) | `0` | `65535` | `6` | `0 / 755 / 16485 / 65535` |
| `OPENISP_20261222_142451_2.1x.dng` | `3000×4000 uint16` | `1` | `GBRG` (`\x01\x02\x00\x01`) | `0` | `65535` | `6` | `0 / 1496 / 28880 / 65051` |

**目视抽检**：`1.0×` 与 `2.1× ISZ` 样片均为准确竖拍方向（`3000×4000`），色彩自然、无 CFA 偏绿/偏洋红、高 ISO 1997 下皮质桌面纹理干净无涂抹及拼缝。

---

## 6. 遗留与 Phase 3B 衔接项

1. **Stage 3 影调与 HDR**：当前 Phase 3A 为最简线性 sRGB，暗部反差略平；Phase 3B 将接入参考哈苏 **HNCS** 的自然影调曲线（黑位厚度、中灰层次、柔和肩部滚降）与 Android `Gainmap` **ISO 21496-1** HDR JPEG（`1.5–2.0 EV` headroom）。
2. **UI 小修（非阻塞）**：`targetSdkVersion="35"` 默认 edge-to-edge 导致顶部 HUD 文本与系统状态栏轻微重叠，Phase 3B 中添加 `setOnApplyWindowInsetsListener` 即可修复。
3. **安全核验**：未触碰 `/sdcard/DCIM/Camera/`、`AGC 9.6`、`/data/adb/modules/` 或已稳定的 3 个 HDR 模块；验证样片拉取至 git 忽略的 `local_data/outputs/phase3a_verify/`。
