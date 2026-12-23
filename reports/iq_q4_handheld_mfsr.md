# IQ Q4 — 手持亚像素多帧超分融合（Handheld MFSR / 非生成式）报告

> **日期**：2026-12-23  
> **分支**：`feat/iq-q4-handheld-mfsr` → `main`  
> **设备**：魅族 21（`M2461` / SM8650 `pineapple`，Adreno 750 OpenCL）  
> **门禁结论**：**全部通过（PASS）** — PC 端 4 组真实 8 帧手持连拍离线盲测验证实拍亚像素抖动（`0.18–0.81 px`）与显著解析力提升（`1.0×` `+21.9%–28.1%`、`2.0×` `+26.8%–40.8%`）；端侧以 **抛物线亚像素精配准 + 2D 傅里叶精确相位平移融合**（`HdrPlusConfig::enable_subpixel_mfsr` 可切换）零破坏移植至 Adreno 750 OpenCL，额外 GPU 开销仅 **`~8 ms`**，16/16 核心单测与真机端到端全通过。

---

## 1. PC 端真实 8 帧连拍离线盲测（[`research/src/mfsr/handheld_mfsr.py`](../research/src/mfsr/handheld_mfsr.py)）

在 RTX 3060 上实现非生成式 Handheld MFSR（多尺度 Lucas-Kanade 亚像素光流 + 噪声标定鲁棒性零鬼影掩码 + 结构张量各向异性核融合），并在 4 组魅族 21 真实 8 帧手持 RAW 连拍上与 Stage 1 HDR+ 基线对比：

| 场景 | 实测手持位移 / 亚像素 | 鲁棒性 `N_eff` | `1.0×` 细节 `lap_hf` 增益（RGB Splat） | `2.0×` 超分 `lap_hf` 增益（RGB Splat） | `1.0×` 4ch Bayer 伪彩下降 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `night`（1.0×） | `0.68 px` / `0.14 px` | `6.19` | **`+25.7%`** | **`+34.6%`** | **`-35.9%`** |
| `isz21`（2.1×） | `0.81 px` / `0.16 px` | `5.11` | **`+22.6%`** | **`+26.8%`** | **`-36.6%`** |
| `indoor`（1.0×） | `0.51 px` / `0.13 px` | `6.09` | **`+28.1%`** | **`+38.0%`** | **`-36.2%`** |
| `backlit`（1.0×） | `0.18 px` / `0.08 px` | `6.41` | **`+21.9%`** | **`+40.8%`** | **`-40.2%`** |

**关键工程发现**：实测魅族 21 OIS 下手持 8 帧连拍的微抖动集中在 `0.18–0.81` 全分辨率像素，而原 Stage 1 OpenCL 的 4 通道整数配准（步长 = `2.0` 全分辨率像素）会将该亚像素位移整量化为 `0`，造成高频边缘融合模糊或被维纳滤波器误拒。

---

## 2. Adreno 750 OpenCL 可切换亚像素傅里叶 MFSR 移植

为保持 Stage 2（`PMRID_HP3_ELD` / `ISZ_v1`）、16-bit DNG 与 Stage 3（`RCD + FCS + Defringe + HLRec + HNCS HDR`）100% 原生兼容且零插值模糊，在 [`engine/gpu/hdrplus_kernels.cl.h`](../engine/gpu/hdrplus_kernels.cl.h)、[`hdrplus_opencl.h`](../engine/gpu/hdrplus_opencl.h) 与 [`hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp) 中实现：

1. **精层 1D 抛物线亚像素拟合**（`align_pyramid_level_wg`）：复用最精层 `5×5` 局部共享内存 SAD 网格，零额外访存计算 `sub_dy, sub_dx ∈ [-0.5, +0.5]`（4ch 像素，即 `[-1.0, +1.0]` 全分辨率 Bayer 像素）。
2. **2D 傅里叶精确相位平移融合**（`wiener_merge_32x32_fast`）：在 32×32 2D FFT 频域直接对备选帧施加 $\exp\!\left(+j \frac{2\pi}{32}(u_s \delta_x + v_s \delta_y)\right)$ 精确 sinc 相位对齐（Nyquist 频点零相位保证严格实数逆变换），无空间插值模糊、保留全部维纳频域去鬼影与降噪能力；通过 `HdrPlusConfig::enable_subpixel_mfsr`（默认 `true`）一键切换。

---

## 3. 验证结果

- **SM8650 ARM64 真机核心单测（`test_core_cpu`，16/16 PASS）**：
  - `[TEST 16] Sub-pixel Fourier MFSR`：宽带纹理 + ISO 1600 噪声 + 亚像素位移下，`N_eff` 由 `3.450 → 3.471`，整图 PSNR 提升 `+0.14 dB`（无噪对比 `+0.77 dB`）。
- **魅族 21 真机 Q1+Q2+Q3+Q4 全栈实拍验证（`2.0x ISZ` 8 帧 12MP）**：
  - `OpenCL initialized: QUALCOMM Adreno(TM) 750 (CU=6, localMem=32KB)`
  - `SELF_TEST=PASS | opencl_ok=1 | npu_ok=1 mem=ION_ZERO_COPY exec_ok=1 tile_ms=1.261 isz_model=1 isz_tile_ms=1.347`
  - `BURST_DONE 4000x3000(8f) profile=2.0x_isz npu_model=isz_v1 ... align=406.1 wiener=656.1 s2=148.9(npu=91.2) s3=751.0 total=2294.5 ms`（较改前仅增加 `~8 ms`，`verified_gm=true`）。
