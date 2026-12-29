# Phase 2 Report: `c24_nhwc` 残差降噪（`D=0.15`, `zp=128`）训练、定向防拖影微调与编译验收

- **分支**: `exp/npu-video-denoise`
- **模型**: `VideoDenoiseNetV1(in_ch=12, channels=(24, 48, 96), num_mid_blocks=2, residual_mode=True, max_delta=0.15)`（`85,980` 参数，`10.101 GMACs`）
- **训练硬件**: RTX 3060 Laptop GPU 6GB（`sm8650-research`, PyTorch `2.6.0+cu124`, `PYTHONNOUSERSITE=1`）
- **训练过程**:
  - **v1 基线**：40 epochs FP32 + 15 epochs 递归 QAT（`23m 58s`）
  - **v2 定向防拖影补训**：从 v1 `FP32` best 热启动，加入运动加权防拖影惩罚（`w_mot = 1 + 4 * clamp(|gt_t - gt_{t-1}| / 0.05, 0, 1)`，首帧权重提至 `0.8`），20 epochs FP32 (`lr=4e-4`) + 10 epochs 递归 QAT (`lr=1.5e-4`)（`14m 50s`）

---

## 1. 12 组固定验证集逐 Clip 对比（v1 → v2，稳态帧 `t=1..4`）

| 场景 Clip | Noisy PSNR | v1 QAT | v1 增益 | v2 FP32（上限） | **v2 QAT W8A8** | **v2 增益** | **v2 vs v1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `iso400_static` | 40.583 dB | 40.347 dB | -0.236 dB | 41.817 dB | **41.632 dB** | **+1.049 dB** | **+1.285 dB** |
| `iso400_pan` | 38.130 dB | 38.926 dB | +0.796 dB | 39.216 dB | **39.176 dB** | **+1.046 dB** | +0.250 dB |
| `iso400_fg` | 37.583 dB | 37.656 dB | +0.073 dB | 37.611 dB | **37.587 dB** | **+0.004 dB** | -0.069 dB |
| `iso1600_static` | 34.118 dB | 34.525 dB | +0.407 dB | 34.893 dB | **34.837 dB** | **+0.719 dB** | +0.312 dB |
| `iso1600_pan` | 39.679 dB | 39.694 dB | +0.015 dB | 39.898 dB | **39.756 dB** | **+0.077 dB** | +0.062 dB |
| `iso1600_fg` | 35.336 dB | 36.522 dB | +1.186 dB | 36.124 dB | **36.110 dB** | **+0.774 dB** | -0.412 dB |
| `iso3200_static` | 32.535 dB | 31.650 dB | **-0.885 dB** | 32.427 dB | **32.435 dB** | **-0.100 dB** | **+0.785 dB** |
| `iso3200_pan` | 32.612 dB | 31.442 dB | **-1.170 dB** | 32.609 dB | **32.596 dB** | **-0.016 dB** | **+1.154 dB** |
| `iso3200_fg` | 31.767 dB | 33.108 dB | +1.341 dB | 32.654 dB | **32.557 dB** | **+0.790 dB** | -0.551 dB |
| `iso6400_static` | 28.546 dB | 28.849 dB | +0.303 dB | 28.628 dB | **28.635 dB** | **+0.089 dB** | -0.214 dB |
| `iso6400_pan` | 29.285 dB | 31.871 dB | +2.586 dB | 31.555 dB | **31.407 dB** | **+2.122 dB** | -0.464 dB |
| `iso6400_fg` | 33.804 dB | 34.147 dB | +0.343 dB | 34.051 dB | **33.930 dB** | **+0.126 dB** | -0.217 dB |
| **12 组均值** | **34.498 dB** | **34.895 dB** | **+0.397 dB** | **35.124 dB** | **35.055 dB** | **+0.556 dB** | **+0.159 dB** |

> **QAT 量化掉点**：`v2 FP32` (`35.124 dB`) → `v2 PTQ IO+delta zp=128` (`35.121 dB`, `-0.003 dB`) → `v2 QAT W8A8` (`35.055 dB`, `-0.069 dB`)。

---

## 2. 10 帧暗部平滑渐变防色带 / 防 DC 漂移专项审计（第 9 帧稳态）

| 序列 | Noisy PSNR | v1 QAT | **v2 QAT W8A8** | v2 噪声 Std | v2 DC 漂移 `mean(Δ)` | v2 分通道 `(dR, dG, dB)` |
|---|---:|---:|---:|---|---:|---|
| `darkgrad_iso1600_static` | 34.944 dB | 39.864 dB (+4.92) | **38.496 dB (+3.55 dB)** | `0.01790 → 0.01184` (-34%) | **`-0.000799`** | `(-0.00157, -0.00043, -0.00040)` |
| `darkgrad_iso3200_pan` | 32.508 dB | 37.463 dB (+4.96) | **36.071 dB (+3.56 dB)** | `0.02355 → 0.01543` (-34%) | **`-0.001425`** | `(-0.00232, -0.00073, -0.00123)` |

4× 对比度拉伸对比图：[darkgrad_iso1600_static_qat_4x.png](file:///c:/Projects/sm8650-open-isp/reports/video_denoise_v1_crops/darkgrad_iso1600_static_qat_4x.png)、[darkgrad_iso3200_pan_qat_4x.png](file:///c:/Projects/sm8650-open-isp/reports/video_denoise_v1_crops/darkgrad_iso3200_pan_qat_4x.png)。

---

## 3. HTP v75 导出与 `offset=-128` 零点锁定验收（v2）

- **ONNX**: `local_data/checkpoints/video_denoise_v1/video_denoise_c24_res_qat.onnx`（`355,337 bytes`）
- **HTP v75 `.bin`**: `local_data/qnn_binaries/video_denoise_c24_res_qat_nhwc_w8a8_v75.bin`（**`937,984 bytes` / `0.89 MB`**）
- **算子与位宽**: `Transpose = 0`，`uFxp_8 = 75` / `uFxp_16 = 0` / `Float_32 = 0`
- **I/O 契约冻结**:
  - `input_curr` / `input_prev`: `UFIXED_POINT_8`, `[1, 540, 960, 12]`, `scale=0.0039215689 (1/255)`, **`offset=0`**
  - `output_curr` (`delta`): `UFIXED_POINT_8`, `[1, 540, 960, 12]`, **`scale=0.0011811024 (0.15/127)`**, **`offset=-128`**

---

## 4. 真机延迟复核命令（当前 ADB 未连接）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\qnn_export\run_video_denoise_bench.ps1 `
  -ModelName video_denoise_c24_res_qat_nhwc `
  -Modes w8a8 `
  -CalibDir local_data\qnn_calib\video_denoise_c24_res_1080p_nhwc `
  -NumFrames 30
```

---

## 5. 止损结项纪要（2026-12-29）

本项目已于阶段三完成后正式止损结项，终止第二阶段 v3 训练及所有 Open Gate NPU 视频降噪后续开发；录像与实况管线均恢复默认关闭 NPU 降噪（仅保留无副作用的 GLES 3.1 Compute `20×20` 共享内存 `PASS0` 同色 8 邻域 Bayer DPC 热像素修复）：

1. **底层链路已 100% 验真**：
   - `AHardwareBuffer` ↔ `EGLImageKHR` ↔ `QnnMem_register(ION)` 零拷贝（`AHB_ZERO_COPY`）工作正常，stride 严格对齐、零错行；
   - 15 帧递归环零 DC 漂移（`prev_f15 mean = 84.61` vs `curr_f15 mean = 84.57`）；
   - 真机输出与 PC PyTorch `c24_res_qat_best.pth` 数值完全一致（`f01 MAE = 0.00197`，`f15 MAE = 0.00194`，`q` 范围 `[38, 187]`，零负向饱和）。
2. **止损核心原因**：
   - 在真实 `enc=true` 4:3 Open Gate（`3840×2880` 11MP 180M HEVC Main10）负载下，即便 **`noNPU+noHF` 纯基线**冷机耗时也已达 **`25.19 ms`**、微热 **`29.87 ms`**（最大头为 `apply = 13.67–14.76 ms`），已无余量容纳 NPU（`5.6–6.3 ms`）及打包/显影带宽开销（`NPU+HF` 串行 `35.2–36.9 ms`，实录掉至 `28.6 fps`）；
   - `11MP → 1080p` 面积比达 **`5.33×`**，单个 `1080p` 残差像素理论最多覆盖不到 **20%** 的独立高频噪声方差，投入产出比过低。
3. **后续可选备忘（当前不执行）**：
   - 若未来优化 Open Gate 裸录帧率或发热，应优先排查基线 `apply` 阶段编码器与预览重复执行完整显影的开销，而非引入 NPU。
