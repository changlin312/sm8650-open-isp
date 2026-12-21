# Phase 2C — `engine/` 端侧 C++ 异构管线原型与魅族 21 真机验证报告

- **日期**：2026-12-21
- **分支**：`feat/phase2c-cpp-engine`（基于已合并打标的 **`main` / `v0.3.0`**）
- **设备**：魅族 21（SM8650 `pineapple`, `461QYFDQ2247V`, 混血 ROM `/system` `PLK110` ColorOS 17 + `/vendor` Meizu 21 stock）
- **执行上下文**：**Non-Root `shell (uid=2000)`**, `u:r:shell:s0`, 隔离目录 `/data/local/tmp/sm8650_open_isp/engine_p2c/`
- **工具链**：
  - Android NDK `27.2.12479018`（Clang 18.0.3, `arm64-v8a`, `android-33`, `c++_static`）
  - CMake `3.31.6` + Ninja
  - QAIRT `2.53.0.261127`（QNN Core API `2.42.0`, System Context API `v3`）

## 1. 里程碑前置与模块架构

- 将 `feat/phase2-pmrid-htp-v75`（`98490f2`）`--no-ff` 合并回 `main`（`23e908b`）并打附注标签 **`v0.3.0`**。
- 通过 `sdkmanager` 安装 `ndk;27.2.12479018` 与 `cmake;3.31.6`，并登记至 [`manifests/sdk-versions.yml`](../manifests/sdk-versions.yml)。

| 模块 | 文件 | 职责与关键设计 |
| :--- | :--- | :--- |
| **`core/`** | [`dng_io.h`](../engine/core/dng_io.h), [`dng_io.cpp`](../engine/core/dng_io.cpp) | 无压缩 16-bit Bayer DNG 读写（`II`/`MM` 端序、SubIFD、strip/tile、逐通道黑电平归一化、`BlackLevel=0`/`WhiteLevel=65535` 回写）、`burst_meta.json` ISO 解析 |
| **`core/`** | [`hp3_ksigma.h`](../engine/core/hp3_ksigma.h), [`hp3_ksigma.cpp`](../engine/core/hp3_ksigma.cpp) | 三星 HP3 `1.0x` ELD 噪声参数 JSON 加载，双精度 `KSigma` 仿射变换（支持多帧融合后 `N_eff` 折算） |
| **`core/`** | [`bayer_tiler.h`](../engine/core/bayer_tiler.h), [`bayer_tiler.cpp`](../engine/core/bayer_tiler.cpp) | 偶数坐标对齐 `512×512`（`32px` 重叠 / `480px` 步长）Overlap-Tile 网格（`4000×3000` → **`63 tiles`**）、`GBRG→RGGB` 垂直翻转、`uFxp_16` 融合量化/反量化、余弦羽化拼接、按 `2×2` quad 均值的亮度自适应残差混合 `α` |
| **`gpu/`** | [`opencl_dyn.h`](../engine/gpu/opencl_dyn.h), [`opencl_dyn.cpp`](../engine/gpu/opencl_dyn.cpp) | 零外部头文件依赖的动态 `libOpenCL.so` 加载器（`/vendor/lib64/libOpenCL.so`，Non-Root `shell` 可直接加载） |
| **`gpu/`** | [`hdrplus_kernels.cl.h`](../engine/gpu/hdrplus_kernels.cl.h), [`hdrplus_opencl.h`](../engine/gpu/hdrplus_opencl.h), [`hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp) | Adreno 750 OpenCL 四层金字塔 L1 对齐 + 4 相位无锁 `32×32` radix-2 2D FFT 频域维纳融合（纯 `__local` 共享内存原地蝶形 FFT），附带 CPU 参考实现 |
| **`npu/`** | [`qnn_htp_runner.h`](../engine/npu/qnn_htp_runner.h), [`qnn_htp_runner.cpp`](../engine/npu/qnn_htp_runner.cpp) | 常驻 Qualcomm QNN C API 运行时：自动解析 Context Binary 图名与 `uFxp_16` 量化参数、`DCVS_V3` burst + `rpc_control_latency=100`、`rpcmem` / `QNN_MEM_TYPE_ION` 零拷贝（支持回退 `RAW_REUSED`） |
| **`cli/`** | [`main.cpp`](../engine/cli/main.cpp) | `raw_pipe_cli` 三模式：`--bench-tile`、`--input-dng`、`--burst-dir` |

## 2. 交叉编译与 PC 主机单测

- **Android `arm64-v8a`**：[`engine/build_android.ps1`](../engine/build_android.ps1) 零错误生成 `raw_pipe_cli`（`2,751,440 B`, `ELF64 AArch64`）与 `libmyrawpipe.so`（`3,077,736 B`）。
- **PC 主机单测**（[`engine/tests/test_core_cpu.cpp`](../engine/tests/test_core_cpu.cpp)）：
  - `KSigma(ISO=1497, N_eff=6.51)` C++ vs Python：`cvt_k=6.95962592`, `cvt_b=26.24241471`（8 位小数完全一致；float32 往返 `1.192e-07`）
  - `TileGrid(3000×4000, 512, 32)`：`padded=3392×4352`, **`tiles=63`**
  - `32×32` 2D FFT 往返：`1.609e-06`
  - 12MP `GBRG` DNG 往返（C++ ↔ Python）：**`max_abs_diff = 0.000000e+00`**
  - `uFxp_16` 量化 vs `pmrid_input_night_u16.raw`：`max_lsb = 1`

## 3. 真机实测性能（Non-Root `shell`, `night` `4000×3000` 8 帧 burst）

- **OpenCL 设备**：`QUALCOMM Adreno(TM) 750 (CU=6, localMem=32KB)`
- **关键修复记录**：首轮真机跑通后发现 Adreno 750 OpenCL LLVM 编译器对 `float2 line[32]` 私有数组传参 + `tmp[32]` 查表位反转存在异常（导致 `acc ≈ 0`、`n_eff = 8.000`）。改为**零私有数组、零指针传参、纯 `__local float2[32][33]` 原地蝶形 FFT + 5-bit `bitrev5()` 交换**后一次修复，`n_eff = 6.514` 与 PC PyTorch CUDA `6.51` 精确对齐。

### 3.1 常驻 Hexagon HTP v75 基准（63 tiles = 12MP）

| 模式 | `init_ms` | 63 tiles 总耗时 | mean | min | p50 | max | 对比 Phase 2B `qnn-net-run` (`866 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ION_ZERO_COPY`** (`QNN_MEM_TYPE_ION`) | `207.10 ms` | **`94.73 ms`** | **`1.503 ms`** | `1.315 ms` | `1.411 ms` | `2.979 ms` | **`9.1×` 提速** |
| `RAW_REUSED` (`--no-ion`) | `217.85 ms` | `108.89 ms` | `1.727 ms` | `1.463 ms` | `1.667 ms` | `4.183 ms` | `8.0×` 提速 |

> `ION_ZERO_COPY` 相比 `RAW_REUSED` 节省 **`14.16 ms` (`-13.0%`)**，且输出 **`max_abs_lsb = 0`（100% Bit-Exact）**。

### 3.2 Stage-2 12MP 与完整 8 帧端到端分阶段耗时

| 阶段 | Stage-2 (`--input-dng --full-ai`) | 完整 8 帧 E2E (`--burst-dir`) |
| :--- | :---: | :---: |
| DNG 读取 (`load_ms`) | `54.14 ms` | `293.50 ms` |
| Adreno 750 OpenCL 上传 (`upload_ms`) | — | `573.54 ms` |
| Adreno 750 四层金字塔对齐 (`align_ms`) | — | `2,686.02 ms` |
| Adreno 750 `32×32` 2D FFT 维纳融合 (`wiener_ms`) | — | `6,340.21 ms` |
| OpenCL 下载 (`download_ms`) | — | `41.59 ms` |
| **Stage-1 `HDR+` 总计 (`merge_ms`)** | — | **`9,725.78 ms`** (`n_eff = 6.514`) |
| QNN HTP v75 初始化 (`qnn_init_ms`) | `201.55 ms` | `157.48 ms` |
| 63-tile `pack_ms` (CPU 切块+翻转+KSigma+u16) | `93.00 ms` | `97.76 ms` |
| **63-tile `npu_ms` (常驻 HTP v75 ION)** | **`81.87 ms`** | **`83.33 ms`** |
| 63-tile `unpack_ms` (反量化+羽化拼接) | `73.55 ms` | `78.00 ms` |
| 亮度自适应残差混合 (`blend_ms`) | `19.62 ms` | `36.26 ms` |
| **Stage-2 总计 (`stage2_ms`, 含 HTP)** | **`390.41 ms`** | **`380.75 ms`** |
| DNG 写回 (`write_ms`) | `57.77 ms` | `57.11 ms` |

### 3.3 整套 4 项连续测试温升 ΔT

| 传感器区域 | 测试前 | 测试后 | 温升 ΔT |
| :--- | :---: | :---: | :---: |
| `battery` | `28.0°C` | `28.0°C` | **`+0.0°C`** |
| `skin-msm-therm` | `31.01°C` | `31.18°C` | **`+0.17°C`** |
| `nsphvx-0 / 1` | `34.9 / 35.2°C` | `40.7 / 41.1°C` | `+5.8–5.9°C` |
| `nsphmx-0` | `34.5°C` | `39.9°C` | `+5.4°C` |
| `gpuss-0 / 4` | `34.1 / 34.5°C` | `39.5 / 39.9°C` | `+5.4°C` |

## 4. 真机像素级一致性核对（vs PC 参考）

| 对比项 | Linear PSNR | MAE (DN) | 通道偏置 `Gr/B/R/Gb` (DN) / 说明 |
| :--- | :---: | :---: | :--- |
| Tile `ION_ZERO_COPY` vs `RAW_REUSED` | — | `0.0000` | **`max_abs_lsb = 0`**（100% Bit-Exact） |
| Tile C++ ION vs Phase 2B `qnn-net-run` | — | — | `max_diff_k = 0.116272`, `mean_diff_k = 0.008351` |
| **Stage-2 12MP vs PC `05_pmrid_hp3_eld_v1_full.dng`** | **`78.57 dB`** | **`0.0689`** | `+0.0042 / +0.0065 / -0.0069 / +0.0339`（零拼缝、零 NaN） |
| **E2E Adreno OpenCL HDR+ vs PC CUDA HDR+** | **`63.63 dB`** | **`0.0219`** | `-0.0002 / +0.0002 / -0.0002 / +0.0012`（`n_eff=6.514` vs `6.51`） |
| **E2E 最终自适应 DNG vs PC `06_pmrid_hp3_eld_v1_adapt.dng`** | **`64.06 dB`** | **`0.0848`** | 完整异构闭环 PASS |

## 5. 下一步（Phase 2D 性能优化方向）

功能与精度已全部远超门禁（Stage-2 **`78.57 dB`** / **`381 ms`**、HDR+ **`63.63 dB`**），当前唯一明显瓶颈在 Stage-1 OpenCL `HDR+` 原型实现（`9.7s`），优化空间巨大：
1. **Wiener FFT 并行化**：当前每个 work-group 仅 `32` 线程串行跑 `16` 个蝶形 + `cos/sin` 实时计算且循环内重读 `alt` 7 次；改用预计算 `twiddle` 常量表 + `float4` 向量化 / 并行 butterfly（或直接用 OpenCL Image/FP16），预计可压到 **`~300–600 ms`**。
2. **对齐金字塔优化**：当前 `align_pyramid_level` 单线程串行扫 `81` 候选点；改用工作组协同 SAD 归约 + 粗层全帧共享 + `half` 亮度，预计从 `2.69s` 压到 **`~100–250 ms`**。
3. **零拷贝 DMA 链**：将 `alt_4ch_stack` 的 Host 往返拷贝（`upload_ms = 574 ms`）替换为 `clEnqueueCopyBuffer` 或直接偏移打包；将 Stage-2 `pack/unpack` 用 ARM NEON + OpenCL/多线程流水与 `npu_ms = 83 ms` 重叠，预计 Stage-2 可从 `381 ms` 压至 **`~120–160 ms`**。
4. **整幅 12MP 端到端目标**：从当前 `~10.5s` 优化至 **`< 1.0–1.5s`**，即可推进独立 Android Camera2 测试 App 联调。
