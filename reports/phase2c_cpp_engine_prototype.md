# Phase 2C — `engine/` 端侧 C++ 异构管线原型报告

- **日期**：2026-12-21
- **分支**：`feat/phase2c-cpp-engine`（基于已合并打标的 **`main` / `v0.3.0`**）
- **工具链**：
  - Android NDK `27.2.12479018`（Clang 18.0.3, `arm64-v8a`, `android-33`, `c++_static`）
  - CMake `3.31.6` + Ninja
  - QAIRT `2.53.0.261127`（QNN Core API `2.42.0`, System Context API `v3`）

## 1. 里程碑前置操作（`v0.3.0`）

- 将 `feat/phase2-pmrid-htp-v75`（`98490f2`）`--no-ff` 合并回 `main`（`23e908b`）并打附注标签 **`v0.3.0`**。
- 通过 `sdkmanager` 安装 `ndk;27.2.12479018` 与 `cmake;3.31.6`，并登记至 [`manifests/sdk-versions.yml`](../manifests/sdk-versions.yml)。

## 2. `engine/` 模块架构

| 模块 | 文件 | 职责与关键设计 |
| :--- | :--- | :--- |
| **`core/`** | [`dng_io.h`](../engine/core/dng_io.h), [`dng_io.cpp`](../engine/core/dng_io.cpp) | 无压缩 16-bit Bayer DNG 读写（`II`/`MM` 端序、SubIFD、strip/tile、逐通道黑电平归一化、`BlackLevel=0`/`WhiteLevel=65535` 回写）、`burst_meta.json` ISO 解析 |
| **`core/`** | [`hp3_ksigma.h`](../engine/core/hp3_ksigma.h), [`hp3_ksigma.cpp`](../engine/core/hp3_ksigma.cpp) | 三星 HP3 `1.0x` ELD 噪声参数 JSON 加载，双精度 `KSigma` 仿射变换（支持多帧融合后 `N_eff` 折算，融合缩放因子与偏置） |
| **`core/`** | [`bayer_tiler.h`](../engine/core/bayer_tiler.h), [`bayer_tiler.cpp`](../engine/core/bayer_tiler.cpp) | 偶数坐标对齐 `512×512`（`32px` 重叠 / `480px` 步长）Overlap-Tile 网格（`4000×3000` → **`63 tiles`**）、`GBRG→RGGB` 垂直翻转、`uFxp_16` 融合量化/反量化、余弦羽化拼接、按 `2×2` quad 均值的亮度自适应残差混合 `α` |
| **`gpu/`** | [`opencl_dyn.h`](../engine/gpu/opencl_dyn.h), [`opencl_dyn.cpp`](../engine/gpu/opencl_dyn.cpp) | 零外部头文件依赖的动态 `libOpenCL.so` 加载器（优先 `/vendor/lib64/libOpenCL.so`） |
| **`gpu/`** | [`hdrplus_kernels.cl.h`](../engine/gpu/hdrplus_kernels.cl.h), [`hdrplus_opencl.h`](../engine/gpu/hdrplus_opencl.h), [`hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp) | Adreno 750 OpenCL 四层金字塔 L1 对齐 + 4 相位无锁 `32×32` radix-2 2D FFT 频域维纳融合（共享内存 `__local float2[32][33]` 防 bank 冲突），附带同算法 CPU 参考实现 |
| **`npu/`** | [`qnn_htp_runner.h`](../engine/npu/qnn_htp_runner.h), [`qnn_htp_runner.cpp`](../engine/npu/qnn_htp_runner.cpp) | 常驻 Qualcomm QNN C API 运行时（`dlopen` `libQnnHtp.so` + `libQnnSystem.so`）：自动解析 Context Binary 图名与 `uFxp_16` 量化参数、启用 `DCVS_V3` burst + `rpc_control_latency=100`、优先 `rpcmem` / `QNN_MEM_TYPE_ION` 零拷贝（失败自动无缝回退 64B 对齐 `RAW_REUSED`） |
| **`cli/`** | [`main.cpp`](../engine/cli/main.cpp) | `raw_pipe_cli` 支持三模式：`--bench-tile`（常驻 HTP tile 基准）、`--input-dng`（Stage-2 12MP 63-tile 降噪）、`--burst-dir`（完整端到端 8 帧 `HDR+` + `HTP v75` + 残差混合） |

## 3. 已验证结果（交叉编译 + PC 主机单测）

### 3.1 Android `arm64-v8a` 交叉编译

通过 [`engine/build_android.ps1`](../engine/build_android.ps1) 编译输出至 `local_data/build_android_arm64/`（不入库）：

| 产物 | 大小 | ELF 格式 | 状态 |
| :--- | :---: | :---: | :---: |
| `raw_pipe_cli` | `2,749,832 B` (`2.62 MiB`) | `ELF64` `AArch64` PIE | **PASS（零错误）** |
| `libmyrawpipe.so` | `3,076,056 B` (`2.93 MiB`) | `ELF64` `AArch64` Shared | **PASS（零错误）** |

> 仅存在 4 条来自 QAIRT 头文件宏 `QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT` 自身的 `-Wmissing-braces` 提示，业务代码零警告、零错误。

### 3.2 PC 主机单元测试 & C++ ↔ Python 数值一致性

运行 [`engine/tests/test_core_cpu.cpp`](../engine/tests/test_core_cpu.cpp) 与 Python 参考实现核对：

| 验证项 | 实测结果 | 门禁 |
| :--- | :---: | :---: |
| `KSigma(ISO=1497, N_eff=6.51)` C++ vs Python | `cvt_k=6.95962592`, `cvt_b=26.24241471`（**8 位小数完全一致**） | `< 1e-6` |
| `KSigma` float32 往返误差 | `1.192e-07` | `< 1e-5` |
| `TileGrid(3000×4000, 512, 32)` | `padded=3392×4352`, **`tiles=63`**（全偶数坐标） | `= 63` |
| `32×32` 2D radix-2 FFT/IFFT 往返误差 | `1.609e-06` | `< 1e-5` |
| 12MP `GBRG` DNG 往返（C++ 读 → 写 → C++ / Python 重读） | **`max_abs_diff = 0.000000e+00`**（Bit-Exact） | `<= 1/65535` |
| `uFxp_16` 量化 vs `pmrid_input_night_u16.raw` | `max_lsb = 1`（`nearbyint` vs `np.round` 0.5 舍入边界） | `<= 1 LSB` |
| CPU HDR+ `2×(128×128)` 合成冒烟测试 | `n_eff = 1.966`, `total_ms = 3.00 ms` | PASS |

## 4. 真机验证状态（待接入魅族 21）

本次收尾时 `adb devices -l` 未检测到已连接的魅族 21 设备，因此真机基准与像素级一致性脚本已就绪但尚未执行。接入手机后直接运行以下命令即可在隔离目录 `/data/local/tmp/sm8650_open_isp/engine_p2c/` 下以 **Non-Root `shell (uid=2000)`** 完成全部 4 项验证（`ION_ZERO_COPY` vs `RAW_REUSED` 63 tiles 延迟、Stage-2 12MP DNG vs PC PSNR、完整 8 帧 Adreno 750 OpenCL HDR+ + Hexagon HTP v75 E2E 延迟/温升/PSNR）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\qnn_bench\run_phase2c_engine_bench.ps1
```
