# Phase 2D — `engine/` 端到端异构加速优化报告

- **日期**：2026-12-22
- **分支**：`feat/phase2d-opencl-neon-opt`（基于已发布并推送 GitHub 的 **`main` / `v0.4.0`**）
- **设备**：魅族 21（SM8650 `pineapple`, `461QYFDQ2247V`, **Non-Root `shell (uid=2000)`**）
- **场景**：`night` `4000×3000` 8 帧 `GBRG` burst（`ISO = 1497`, `N_eff = 6.514`）

## 1. 核心优化项

1. **Stage-1 Adreno 750 OpenCL 零往返 + 缓冲池缓存**（[`hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp), [`hdrplus_kernels.cl.h`](../engine/gpu/hdrplus_kernels.cl.h)）：
   - `zero_float_buf` GPU 端清零，消除 48 MB CPU 分配与上传；
   - `pack_4ch_and_luma` / `align_pyramid_level_wg` 支持 `frame_slot` / `shift_slot` 直写，彻底消除 `7 × 96 MB` Host 往返拷贝；
   - `HdrPlusMerger` 内部缓存持久化 OpenCL 缓冲池，剥离一次性 `alloc_ms` 与稳态 `upload_ms`，去掉帧间多余 `clFinish()`。
2. **64 线程工作组协同金字塔对齐（`align_pyramid_level_wg`）**：
   - `local_size = (64, 1)` 匹配 Adreno 750 wavefront，协同加载 `ref_s[1024]` + `alt_s[1296]` 至共享内存（`~10.1 KB`）；
   - 粗层（`rad=4`, 81 候选）按线程并行评估候选 + 树型最小归约；细层（`t=32, rad=2`）64 线程协同求 L1 SAD。
3. **128 线程寄存器驻留并行 `32×32` 2D FFT 维纳融合（`wiener_merge_32x32_fast`）**：
   - 预计算 `__constant float2 kTwiddle32[16]`（零运行时 `cos/sin`）；
   - 单块 `__local float2 smem[32][33]`（`8.25 KB`，较 Phase 2C `25.6 KB` 缩减 **`3×`**）；
   - `local_size = (16, 8)` 按 `(tile, ch)` 发射，每线程将 8 个频域 bin 驻留寄存器，零私有数组/指针传参。
4. **Stage-2 2-Slot 双缓冲 `ION_ZERO_COPY` 流水线与融合访存**（[`qnn_htp_runner.cpp`](../engine/npu/qnn_htp_runner.cpp), [`bayer_tiler.cpp`](../engine/core/bayer_tiler.cpp), [`dng_io.cpp`](../engine/core/dng_io.cpp), [`main.cpp`](../engine/cli/main.cpp)）：
   - `QnnHtpRunner` 注册 2 组 `rpcmem`/ION 缓冲槽位，通过**单一常驻 worker 线程**并行重叠 CPU `pack(i+1) + unpack(i-1)` 与 HTP `execute_slot(i & 1)`；
   - `KSigma + uFxp_16` 融合为单条 float32 FMA + 内区 `48/63 tiles` 免 `reflect_idx` 快路径；
   - `finalize_and_blend_bayer` 四线程融合归一化与亮度自适应残差混合（消除 48 MB 中间缓冲）；
   - `load_burst_dir` 四线程并行 DNG 解码。

## 2. 真机性能对比（Phase 2C `v0.4.0` → Phase 2D）

### 2.1 Stage-1 Adreno 750 OpenCL `HDR+`（8 帧 `4000×3000`）

| 指标 | Phase 2C (`v0.4.0`) | Phase 2D（v1 / v2） | 加速倍数 |
| :--- | :---: | :---: | :---: |
| `alloc_ms`（一次性缓冲池分配，稳态 `0 ms`） | *(计入 upload)* | `918.04 ms` *(冷态一次性)* | — |
| `upload_ms`（GPU 清零 + 参考帧上传） | `573.54 ms` | **`20.54 ms`** | **`27.9×`** |
| `align_ms`（4 层金字塔对齐） | `2,686.02 ms` | **`426.57 – 452.67 ms`** | **`5.9× – 6.3×`** |
| `wiener_ms`（`32×32` 2D FFT 融合） | `6,340.21 ms` | **`650.03 – 892.56 ms`** | **`7.1× – 9.8×`** |
| `download_ms` | `41.59 ms` | **`25.67 – 34.89 ms`** | **`1.2× – 1.6×`** |
| **稳态 `HDR+` 算力（不含冷态 `alloc_ms`）** | **`9,725.78 ms`** | **`~1,150 – 1,365 ms`** | **`7.1× – 8.5×`** |
| 含冷态 `alloc_ms` 总 `merge_ms` | `9,725.78 ms` | `2,019.79 – 2,283.38 ms` | `4.3× – 4.8×` |

### 2.2 Stage-2 Hexagon HTP v75（63 tiles = 12MP `ION_ZERO_COPY`）

| 对比项 | Phase 2C (`v0.4.0`) | Phase 2D (`--no-pipeline`) | Phase 2D (`2-slot` 常驻 worker) | 提速 |
| :--- | :---: | :---: | :---: | :---: |
| `pack_ms` | `97.76 ms` | `42.19 ms` | **`29.45 ms`** | **`3.32×`** |
| `npu_ms` | `83.33 ms` | `83.54 ms` | `90.28 – 90.99 ms` | *(与 CPU 重叠)* |
| `unpack_ms` | `78.00 ms` | `81.58 ms` | `66.30 – 68.21 ms` | `1.18×` |
| `blend_ms`（含融合归一化） | `36.26 ms` *(不含 finalize)* | `74.83 ms` | **`38.98 ms`** | **`~2×` 含 finalize** |
| **Stage-2 总墙钟 `stage2_ms`** | **`380.75 ms`** | `353.70 ms` | **`192.74 – 227.04 ms`** | **`1.68× – 1.98×`** |

- **稳态 12MP 8 帧端到端总算力（`HDR+` 稳态 + `Stage-2 2-slot`）**：从 Phase 2C **`10,106.5 ms`** 降至 **`~1.34 – 1.56 s`**（**`6.5× – 7.5×` 端到端提速**）。
- **单 tile 纯基准**（`--bench-tile 63x`）：`ION_ZERO_COPY` **`90.86 ms`** (`1.441 ms/tile`) vs `RAW_REUSED` `104.90 ms` (`1.664 ms/tile`, **`-13.4%`**)。
- **温升 ΔT**（Phase 2D v1 五项连跑）：`battery +0.0°C`、`skin -0.05°C`、`nsphvx +8.2°C`、`gpuss-0 +7.0°C`。

## 3. 精度与一致性核对（零精度损失）

| 对比项 | Phase 2C (`v0.4.0`) | Phase 2D 实测 | 门禁 |
| :--- | :---: | :---: | :---: |
| Tile `ION_ZERO_COPY` vs `RAW_REUSED` | `max_abs_lsb = 0` | **`max_abs_lsb = 0`** | Bit-Exact PASS |
| **Stage-2 12MP (`2-slot`) vs PC `05_pmrid_hp3_eld_v1_full.dng`** | `78.57 dB` / `0.0689 DN` | **`78.57 dB` / `0.0689 DN`** | `>= 75 dB` PASS |
| **E2E OpenCL `HDR+` vs PC CUDA `02_hdrplus_physical.dng`** | `63.63 dB` / `0.0219 DN` | **`63.62 dB` / `0.0217 DN`** | `>= 60 dB` PASS |
| **E2E 自适应 vs PC `06_pmrid_hp3_eld_v1_adapt.dng`** | `64.06 dB` / `0.0848 DN` | **`64.04 dB` / `0.0849 DN`** | `>= 60 dB` PASS |
| `N_eff`（PC CUDA 参考 `6.51`） | `6.514` | **`6.514`** | PASS |

## 4. 下一步（Phase 3 准备）

- 端侧 `raw_pipe_cli` 异构算力已达实用级（稳态 **`~1.34–1.56 s` / 12MP 8 帧**，Non-Root 可跑，精度 **`78.57 dB` / `63.62 dB`**）。
- 可直接合并打标 `v0.5.0` 并启动 Phase 3：基于 `libmyrawpipe.so` 封装极简 Camera2 拍照 App（常驻 OpenCL + HTP 上下文，零冷启动开销，直接从 `ImageReader` RAW_SENSOR 喂入缓冲！）。
