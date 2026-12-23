# IQ Q1 — 2.0× ISZ 专属 NPU 降噪权重微调与零开销热切报告（`PMRID_HP3_ISZ_v1`）

> **日期**：2026-12-23  
> **分支**：`feat/iq-isz-npu-v1` → `main`  
> **设备**：魅族 21（`M2461` / SM8650 `pineapple`，三星 HP3 Cam 0，`4000×3000` `GBRG`）  
> **门禁结论**：**全部通过（PASS）** — 验证集 PSNR `+1.04 dB`，实拍 `2.0x` 暗场 `ISO 3200/6400` 低频团块噪声较现役 `PMRID_HP3_ELD_v1` 再降 **`6.2–12.4 dB`（2.0×–4.2×）**，实拍 `isz21` 低频彩噪更低且 Sobel 细节保留 `+3.3%`；W8A16 量化保真度 **`70.46 dB`**；真机 HTP v75 共享 ION 零拷贝双 Context 切换耗时 **`0 ms`**、额外初始化仅 **`9.2 ms`**、单图 63-tile NPU 推理耗时 **`90.5 ms`**（与 `eld_v1` 持平）。

---

## 1. 物理噪声建模扩展

在 [`manifests/hp3_eld_noise_profile_2.0x.json`](../manifests/hp3_eld_noise_profile_2.0x.json) 与实测 `2.0x` 暗场（`ISO 3200/6400`）基础上，对 [`research/src/eld/noise_synth.py`](../research/src/eld/noise_synth.py) 扩展了硬件 Remosaic 空间相关与分通道非对称噪声合成（仅在 `spatial_autocorr_mean > 0.05` 时自动激活，`1.0x` 保持位级兼容）：

- **分通道散粒噪声增益非对称**：从非剔除 PTC 点自动提取 `k_lf_per_ch / k_lf_dn` 中位数（`R/Gr/Gb/B = [1.375, 0.612, 0.615, 1.398]`）。
- **精确 3×3 可分离空间相关核**：针对目标 1 阶自相关 $\rho \in [0, 0.48]$ 解析求解 1D 核 $[a, 1-2a, a]$（$a = \frac{2\rho + 1 - \sqrt{1 - 2\rho^2}}{6\rho + 4}$）：
  - 散粒噪声残差使用 DC 增益为 1 的核（同时精确复现 `k_lf_per_ch` 低频 PSD、`k_px_per_ch` 单像素方差与 `rho_x1/y1`）；训练期叠加轻度 `rho` 抖动以泛化 `ISO 100–6400`。
  - 暗场读出噪声使用 L2 归一化核（保留像素级 `sigma_read_dn` 并复现暗场实测 `R/B rho ≈ 0.17`、`G rho ≈ 0.02`）。

---

## 2. 微调与量化编译验证

### 2.1 RTX 3060 AMP 微调（热启动自 `pmrid_hp3_eld_v1_best.pth`）
- 配置：`60 epochs × 256 samples/epoch`，`batch=8`，`lr=8e-5`（Cosine），`Loss = L1 + 0.25 * MultiScaleGradL1`，总耗时 `161.6 s`，峰值显存 `518.9 MiB`。
- 验证集（`hp3_clean_gt_v1/val` + 2.0× ISZ 空间相关噪声，锚点 `2.0x @ ISO 1600`）：
  - Baseline（`E00`）：`val_loss = 0.004097`、`val_grad = 0.004868`、`val_psnr = 57.25 dB`
  - **Best（`E45`）**：**`val_loss = 0.003727`（`-9.0%`）**、**`val_grad = 0.004414`（`-9.3%`）**、**`val_psnr = 58.29 dB`（`+1.04 dB`）**

### 2.2 实拍 2.0× 暗场与真机 `isz21` A/B 对比

| 测试集 | 方案 | 关键指标 | 备注 |
| :--- | :--- | :--- | :--- |
| 实拍 `2.0x` 暗场 `ISO 3200`（单帧） | `ELD_v1 (2→1)` vs **`ISZ_v1 (2→2)`** | `lf_std [R,Gr,Gb,B]`：`[0.277, 0.121, 0.275, 0.266]` → **`[0.084, 0.121, 0.133, 0.064]` DN** | R `-10.4 dB`、B `-12.4 dB`、Gb `-6.3 dB` |
| 实拍 `2.0x` 暗场 `ISO 6400`（单帧） | `ELD_v1 (2→1)` vs **`ISZ_v1 (2→2)`** | `lf_std [R,Gr,Gb,B]`：`[0.572, 0.209, 0.516, 0.439]` → **`[0.189, 0.210, 0.252, 0.124]` DN** | R `-9.6 dB`、B `-11.0 dB`、Gb `-6.2 dB` |
| 真机 HTP v75 `isz21`（`ISO 1881, N_eff=6.26`） | `ELD_v1 (2→1)` vs **`ISZ_v1 (2→2)`** | `sh_LFC`：`2.8535 → 2.7328 DN`；`Sobel grad`：`0.01173 → 0.01211`（`+3.3%`） | `max \|bias\| = 0.114 DN`，`nan = 0`，`npu_ms = 92.6 ms` |

### 2.3 QAIRT 2.53.0.261127 W8A16 编译与 PC 校验（`[1,4,256,256]` NCHW）
- 产物：`pmrid_hp3_isz_v1_w8a16_v75.bin`（**`1,794,048 bytes` / `1.71 MiB`**），SHA256 已登记至 [`manifests/checkpoints.sha256`](../manifests/checkpoints.sha256)。
- 输入/输出量化编码：`input_rggb uFxp_16 (scale=0.061940, offset=-6)`，`output_rggb uFxp_16 (scale=0.061892, offset=-8)`。
- 4 场景精度校验（`verify_pmrid_w8a16_pc.py`）：
  - QNN FP32 (`QnnCpu.dll`) vs PyTorch FP32：**`120.00 dB`**，`max |bias| = 0.00000 DN`
  - QNN W8A16 (`QnnHtp.dll`) vs PyTorch FP32：**`70.46 dB`**（门禁 `≥ 48 dB`），`MAE = 0.17–0.24 DN`

---

## 3. 端侧双 Context 零拷贝热切与真机验收

- **引擎改动**：
  - [`engine/npu/qnn_htp_runner.h`](../engine/npu/qnn_htp_runner.h) / [`qnn_htp_runner.cpp`](../engine/npu/qnn_htp_runner.cpp)：扩展 `QnnHtpRunner` 支持双 Context 槽位（`load_extra_model` + `set_active_model`），复用同一 HTP Backend / Device / Power Config 与 2-slot `rpcmem/ION` 零拷贝缓冲区，零额外 ION 显存占用、切换耗时 `0 ms`。
  - [`engine/api/raw_pipe_api.h`](../engine/api/raw_pipe_api.h) / [`raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)：`RawPipeInitConfig` 新增可选 `model_bin_isz_path`；`use_isz` 且加载成功时自动切换 `npu_model=isz_v1` 并锁定 `2.0x @ ISO 1600` 锚点，否则无缝回退 `eld_v1` 双表路径。
  - Android JNI/Java/APK（`openisp_jni.cpp`、`RawPipeNative.java`、`AssetExtractor.java`、`CaptureQueue.java`、`build_and_install.ps1`）：无压缩打包并解压 `pmrid_hp3_isz_v1_w8a16_v75.bin`（APK 总大小 `13.92 MB`）。
- **魅族 21 真机 Logcat 验收**：
  - `Loaded 2.0x ISZ NPU model: graph=pmrid_hp3_isz_v1_fp32 init_ms=9.18 in_scale=0.061940 in_off=-6`
  - `DAY0_REPORT: SELF_TEST=PASS | selinux=u:r:untrusted_app_34:... | opencl_ok=1 | npu_ok=1 mem=ION_ZERO_COPY exec_ok=1 tile_ms=1.348 isz_model=1 isz_tile_ms=1.402`
  - `BURST_DONE 4000x3000(8f) profile=2.0x_isz npu_model=isz_v1 slot=1 isz_mode=2 zoom=2.00 ... cvt_k=1.660 cvt_b=8.95 n_eff=6.784 ... s2=213.0(npu=90.5) s3=649.8 total=2398.4 ms`
  - `OPENISP_SHOT_DONE ... iso=6400 ... verified_gm=true jpg=OPENISP_20261223_225835_2.0x_HDR.jpg dng=OPENISP_20261223_225835_2.0x_HDR.dng`
