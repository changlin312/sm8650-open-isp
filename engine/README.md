# engine/

Phase 2 端侧跨平台 C++17 / Android NDK 异构引擎（编译目标：`raw_pipe_cli`、`libmyrawpipe.so` 与主机单测 `test_core_cpu`）。

## 模块结构

- `core/`：
  - `dng_io.h/.cpp`：16-bit 无压缩 Bayer DNG 读写（`II`/`MM`、SubIFD、strip/tile、`burst_meta.json` ISO 解析、满量程回写）
  - `hp3_ksigma.h/.cpp`：三星 HP3 `1.0x` ELD 物理噪声参数与 `N_eff` 折算双精度 `KSigma`
  - `bayer_tiler.h/.cpp`：偶数坐标 `512×512`/32px 重叠切块（`4000×3000` → `63 tiles`）、`GBRG→RGGB` 翻转、余弦羽化与 `2×2` quad 亮度自适应残差混合
- `gpu/`：
  - `opencl_dyn.h/.cpp`：零外部头文件动态 `/vendor/lib64/libOpenCL.so` 加载器
  - `hdrplus_kernels.cl.h` & `hdrplus_opencl.h/.cpp`：Adreno 750 OpenCL 四层金字塔 L1 对齐 + `32×32` 2D FFT 频域维纳融合（附 CPU 参考实现）
- `npu/`：
  - `qnn_htp_runner.h/.cpp`：常驻 Qualcomm QNN C API 运行时（`QnnSystemContext` 自动解析量化参数、`DCVS_V3` burst、`rpcmem`/`QNN_MEM_TYPE_ION` 零拷贝与 `RAW_REUSED` 回退）
- `cli/`：`main.cpp`（`raw_pipe_cli` 入口，支持 `--bench-tile`、`--input-dng`、`--burst-dir`）
- `tests/`：`test_core_cpu.cpp`（PC 主机单元测试）

## 编译与验证

```powershell
# 1. Android arm64-v8a 交叉编译（输出到 local_data/build_android_arm64/）
powershell -ExecutionPolicy Bypass -File .\engine\build_android.ps1

# 2. 魅族 21 真机非 Root 基准与像素级一致性验证
powershell -ExecutionPolicy Bypass -File .\scripts\qnn_bench\run_phase2c_engine_bench.ps1
```

## Phase 2C 真机基线（`v0.4.0`, `night` `4000×3000` 8 帧 `GBRG`）

- 常驻 HTP v75 (`ION_ZERO_COPY`, 63 tiles)：**`94.73 ms`**（mean `1.503 ms/tile`, vs `qnn-net-run` `866 ms` 提速 **`9.1×`**）
- Stage-2 12MP (`--full-ai`)：**`390.41 ms`**（vs PC PyTorch FP32 **`78.57 dB` PSNR**, `MAE = 0.0689 DN`）
- Adreno 750 OpenCL HDR+：**`9,725.78 ms`**（Phase 2D 优化目标 `< 1,000 ms`；vs PC CUDA **`63.63 dB` PSNR**, `MAE = 0.0219 DN`, `n_eff = 6.514`）
- 完整 E2E 自适应输出：vs PC **`64.06 dB` PSNR**, `MAE = 0.0848 DN`
