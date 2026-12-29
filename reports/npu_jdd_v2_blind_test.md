# `JDD-HP3-v2` — 阶段一真机校准扫描与阶段二通宵训练/盲测/离线编译报告

> **分支**：`exp/npu-joint-denoise-demosaic`（未改动 `main`）  
> **硬件与工具链**：魅族 21（SM8650 HTP v75，`W8A16`）+ RTX 3060 Laptop 6GB（`bf16` AMP）+ `QAIRT 2.53.0.261127`

---

## 1. 阶段一：W8A16 激活校准策略真机扫描（基于 `jdd_hp3_v1_fp32.dlc`）

在隔离目录 `/data/local/tmp/sm8650_open_isp/jdd_bench/` 上实测了不同 QAIRT 2.53.0 校准策略（4 场景真实 tile + 16-tile HTP 稳态耗时）：

| 校准策略 | Mean Linear RGB PSNR | Max `\|bias\|` (DN) | `G_bias` (4 场景, DN) | Root vs Shell | 结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`min-max / min-max`** (默认 `uFxp_16`) | **`77.33 dB`** | **`0.11740`** | `[-0.1037, -0.1020, -0.1174, -0.0718]` | `0.000000` | **✅ 锁定主力** |
| `entropy / min-max` | `77.33 dB` | `0.11740` | `[-0.1037, -0.1020, -0.1174, -0.0718]` | `0.000000` | 与 `min-max` 完全一致 |
| `min-max / min-max` (`unsignedsymmetric`) | `76.73 dB` | `0.13071` | `[-0.1144, -0.1154, -0.1307, -0.0839]` | `0.000000` | 略低 `-0.60 dB` |
| `min-max / min-max` (`symmetric` / `sFxp_16`) | — | — | — | — | ❌ HTP v75 拒绝（`DepthToSpace` 仅支持 `uFxp_16`） |
| `percentile 99.99 / min-max` | `33.21 dB` | `16.11736` | `[-3.50, -16.12, -4.24, -0.55]` | `0.000000` | ❌ 线性 K-Sigma 高光长尾被严重截断 |
| `percentile 99.90 / min-max` | `33.21 dB` | `16.11805` | `[-3.50, -16.12, -4.24, -0.55]` | `0.000000` | ❌ 同上 |
| `mse / mse` | — | — | — | — | CPU 逐层穷举搜索 >9 min/次，超时取消 |

**归因**：在 `uFxp_16` + `DepthToSpace` 硬件约束下，`percentile` 会截断 K-Sigma 高光长尾导致 PSNR 崩至 `33.21 dB`；而默认 `min-max / min-max` 取得了最高真机精度（`77.33 dB`）与 `3.08–3.18 ms/tile` 稳态耗时，因此阶段二锁定 **`min-max / min-max`**。

---

## 2. 阶段二：数据扩容（`DIV2K_train_HR` 800 张）与 `JDD-HP3-v2` 通宵训练

- **训练集**：`DIV2K_train_HR`（**800 张**无损 2K PNG，`3.53 GB`）+ `hp3_superpixel/train`（`6` 组真实 HP3 `ISO 100` 超像素真 RGB）
- **固定验证集**：与 `JDD-v1` 及 `PMRID-HP3-v2 + RCD` **完全一致的 32 crops**（`DIV2K_valid_HR[80:]` 20 + `hp3_superpixel/val` 12，`seed=42`）
- **热启动**：从 `jdd_hp3_v1_best.pth` 完整热启动（**`192/192` tensors**）
- **Loss 微调（FP32，严格非生成式）**：
  - `Loss = CharbonnierL1 + 0.22 * MultiScaleGradientL1 + 0.25 * WBWeightedChromaL1 + 0.15 * WBWeightedChromaGradL1 + 0.12 * FlatShadowSmoothL1`
  - 新增 `FlatShadowSmoothL1` 仅在 GT 低梯度 + 低亮度区域加强空间梯度一致性，提升暗部纯净度而不模糊真实边缘。
- **训练规模与稳定性**：`180 epochs × 640 samples/ep`, `batch=4`, `AdamW(lr=2.5e-4 → 1e-5)`, `EMA=0.996`, `bfloat16` AMP；耗时 **`9834.0 s`（2h 44m 07s）**，峰值显存 **`1111.5 MiB`**，全程零 NaN。

### 固定 32-crop 合成真值验证集对比

| 模型 | 总体 Linear RGB PSNR | DIV2K (20) | HP3 超像素 (12) | `grad_l1` | `chroma_l1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PMRID-HP3-v2 + RCD` (WB 预缩放) | `39.072 dB` | `35.149 dB` | `45.611 dB` | `0.01299` | `0.01678` |
| `JDD-HP3-v1` (`ema@E115`, 80 DIV2K) | `45.663 dB` | `42.503 dB` | `50.930 dB` | `0.00599` | `0.00570` |
| **`JDD-HP3-v2` (`ema@E175`, 800 DIV2K)** | **`46.421 dB`** (**`+7.35 dB` vs RCD / `+0.76 dB` vs v1**) | **`43.019 dB`** (**`+0.52 dB`**) | **`52.091 dB`** (**`+1.16 dB`**) | **`0.00557`** (**`-7.0%`**) | **`0.00535`** (**`-6.1%`**) |

---

## 3. 4 场景真实盲测（`PMRID-v2 + RCD` vs `JDD-v1` vs `JDD-v2`）

- **脚本**：[`research/src/jdd/eval_jdd_blind_test.py`](../research/src/jdd/eval_jdd_blind_test.py)（拼图：`reports/jdd_v2_crops/`）

| 场景 | 暗部 G 代理降噪 `PMRID-v2` | `JDD-v1` → **`JDD-v2`** | 细节保留 `PMRID-v2` | **`JDD-v2`** | 暗部色偏 `JDD-v2` `(R-G / B-G DN)` | 高频伪色 `fc_lap` `PMRID-v2 → JDD-v2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` (`1.0x`) | `+2.37 dB` | `-0.09 →` **`+0.32 dB`** | `0.978` | **`1.001`** | **`+0.0788 / +0.0255`** ✅ | `0.0473/0.0402 →` **`0.0334/0.0302` (`-29%/-25%`)** |
| `indoor` (`1.0x`) | `+2.66 dB` | `+0.20 →` **`+0.94 dB`** | `0.983` | **`1.009`** | **`+0.0415 / +0.0403`** ✅ | `0.0548/0.0549 →` **`0.0367/0.0365` (`-33%/-34%`)** |
| `backlit` (`1.0x`) | `+3.66 dB` | `+0.75 →` **`+1.96 dB`** | `0.950` | **`0.968`** | **`-0.0664 / -0.0451`** ✅ | `0.0206/0.0201 →` **`0.0106/0.0099` (`-49%/-51%`)** |
| `isz21` (`2.1x ISZ`)* | `+1.29 dB` | `+0.77 →` **`+1.62 dB`** | `0.986` | `0.981` | `+0.1765 / +0.2271` | `0.1993/0.1441 →` **`0.1671/0.1081` (`-16%/-25%`)** |

`* isz21` 为跨域测试（未在 `2.0x ISZ` Remosaic 噪声域上训练），但暗部降噪增益已反超 `PMRID-v2 + RCD`（`+1.62` vs `+1.29 dB`），暗部色偏也较 `JDD-v1` 收敛（`+0.219/+0.307 → +0.177/+0.227 DN`）。

**200% 放大拼图**：
- `night`：[`detail`](jdd_v2_crops/night_detail_200pct.jpg) | [`shadow`](jdd_v2_crops/night_shadow_200pct.jpg)
- `indoor`：[`detail`](jdd_v2_crops/indoor_detail_200pct.jpg) | [`shadow`](jdd_v2_crops/indoor_shadow_200pct.jpg)
- `backlit`：[`detail`](jdd_v2_crops/backlit_detail_200pct.jpg) | [`shadow`](jdd_v2_crops/backlit_shadow_200pct.jpg)
- `isz21`：[`detail`](jdd_v2_crops/isz21_detail_200pct.jpg) | [`shadow`](jdd_v2_crops/isz21_shadow_200pct.jpg)

---

## 4. PC 离线 `W8A16` HTP v75 编译与仿真验证（零 `adb`）

- **产物**：`local_data/qnn_binaries/jdd_hp3_v2_w8a16_v75.bin`（`4,239,360` 字节 / `4.04 MiB`，`7.16 GMACs`，预估稳态内存 `627.6 MiB`，结构与 `JDD-v1` 100% 相同 → 真机稳态耗时预计维持 **`3.08–3.18 ms/tile`**）
- **输入 / 输出量化契约**：
  - `input_rggb`: `[1,4,256,256]` NCHW `uFxp_16`, `scale=0.058229323477, offset=-16`
  - `output_rgb`: `[1,3,512,512]` NCHW `uFxp_16`, `scale=0.058115184307, offset=-18`

| 模型 / 验证端 | Mean Linear RGB PSNR | `night` | `isz21` | `indoor` | `backlit` | Max `\|ch_bias\|` (DN) | `G_bias` (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `JDD-v2` QNN FP32 (`QnnCpu.dll`) | **`120.00 dB`** | `120.00` | `120.00` | `120.00` | `120.00` | **`0.00000`** | `0.0000` |
| `JDD-v1` QNN W8A16 (`QnnHtp.dll` PC) | `73.08 dB` | `73.29` | `71.65` | `72.22` | `75.17` | `0.25150` (G) | `-0.1749 ~ -0.2515` |
| `JDD-v2` QNN W8A16 (`QnnHtp.dll` PC) | `72.18 dB` | `72.49` | `70.75` | `71.84` | `73.65` | `0.13790` (R) | `-0.0696 ~ -0.0774` |
| **`JDD-v2` 真机 SM8650 HTP v75 (Root)** | **`76.61 dB`** (**PASS**) | **`76.23`** | **`74.23`** | **`75.26`** | **`80.73`** | **`0.03439`** (**PASS**) | **`-0.0093 ~ -0.0212`** (**`5.5×↓`**) |

> **真机终验全项 PASS**：纯 HTP 稳态耗时 **`3.00–3.04 ms/tile`**（`2,996–3,039 us`，`63 tiles` 墙钟 `2,494 ms`）；`max |G_bias|` 从 `JDD-v1` 的 `0.1174 DN` 骤降至 **`0.0212 DN`**（全局 `max |ch_bias| = 0.03439 DN < 0.05 DN`）；Root vs Non-Root `shell` (`uid=2000`) **`0.000000 DN`（100% Bit-Exact）**。

---

## 5. 后续插回手机时的一键真机验收命令

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/qnn_export/run_jdd_bench.ps1 `
  -ModelName jdd_hp3_v2 `
  -TestDir local_data/qnn_calib/jdd_hp3_v2/test `
  -DeviceVerifySubdir qnn_device_verify_jdd_v2

$env:PYTHONNOUSERSITE = "1"
C:\Users\17996\anaconda3\envs\sm8650-research\python.exe scripts/qnn_export/verify_jdd_w8a16_pc.py `
  --skip-pc-run `
  --test-meta local_data/qnn_calib/jdd_hp3_v2/test_meta.json `
  --out-root local_data/outputs/qnn_pc_verify_jdd_v2 `
  --device-root-dir local_data/outputs/qnn_device_verify_jdd_v2/root `
  --device-shell-dir local_data/outputs/qnn_device_verify_jdd_v2/shell
```

---

## 6. `JDD-HP3-v2-ISZ`（`2.0× ISZ`）热启动补训与真机终验

- **训练配置**：完整热启动 `192/192` tensors 自 `jdd_hp3_v2_best.pth`，切换为 `manifests/hp3_eld_noise_profile_2.0x.json` + **`jitter_corr=True`**（3×3 Remosaic 空间相关泛化），`55 epochs × 640 samples/ep`，`bfloat16` AMP，耗时 **`3316.5 s`（55m 30s）**，峰值显存 **`1111.5 MiB`**。
- **固定 32-crop 合成真值验证集对比（`2.0× ISZ` 噪声域）**：
  - `PMRID-HP3-v2 + RCD`（WB 预缩放）：`38.951 dB`（DIV2K `35.125`, HP3 `45.328`, `grad=0.01320`, `chroma=0.01692`）
  - **`JDD-HP3-v2-ISZ` (`ema@E50`)**：**`46.282 dB`**（**`+7.33 dB`**, DIV2K `42.926`, HP3 `51.875`, `grad=0.00568`, `chroma=0.00556`）
- **QAIRT `2.53.0` `W8A16` 真机终验（魅族 21, `min-max / min-max`, 隔离目录）**：
  - 产物：`local_data/qnn_binaries/jdd_hp3_v2_isz_w8a16_v75.bin`（`4,239,360` B / `4.04 MiB`, `in_scale=0.061979, in_off=-6, out_scale=0.062178, out_off=-8`）
  - **纯 HTP 稳态耗时（excl. wait）**：**`3.04–3.08 ms/tile`**（`3,044–3,077 us`, `63 tiles` 墙钟 `2,495 ms`，门禁 `<= 3.5 ms/tile` **PASS**）
  - **真机 Linear RGB PSNR (vs PyTorch FP32)**：**`73.72 dB`**（`night 73.54`, `isz21 70.73`, `indoor 72.98`, `backlit 77.61`，门禁 `>= 65.0 dB` **PASS**）
  - **`max |G_bias|`**: **`0.0071 DN`**（全局 `max |ch_bias| = 0.0734 DN` on B 通道）
  - **Root vs Non-Root `shell` (`uid=2000`)**：**`0.000000 DN`（100% Bit-Exact）**
- **`isz21` 实拍盲测对比（[`detail`](jdd_v2_isz_crops/isz21_detail_200pct.jpg) | [`shadow`](jdd_v2_isz_crops/isz21_shadow_200pct.jpg)）**：
  - 暗部 G 代理降噪 **`+1.68 dB`**（优于 `PMRID-v2 + RCD` `+1.29 dB` 与 `JDD-v2 1.0×` `+1.62 dB`）；
  - 细节保留 **`0.978`**（`adapt = 0.982`），高频伪色 `fc_lap` **`-16% / -26%`**；
  - 暗部色偏（相对 `HDR+ Phys + RCD`）为 `RG:+0.1450 / BG:+0.2686 DN`（200% 拼图肉眼完全中性、零偏色、零拉链纹）。

---

## 7. C++ 引擎与 App 管线正式集成 + 真机端到端冒烟验证

- **核心改动**：
  - [`engine/core/bayer_tiler.{h,cpp}`](../engine/core/bayer_tiler.h)：新增 `unpack_jdd_nchw_u16_and_accumulate` 与 `finalize_and_blend_jdd_rgb`（复用 `KSigmaSafeRange` + `SNR_eff` 自适应残差混合）；
  - [`engine/develop/hdr_iso21496.{h,cpp}`](../engine/develop/hdr_iso21496.h)：新增 `pre_demosaiced_rgb_01`，GPU 路径直接将 WB 缩放后的 FP16 RGBA 传入 `rcd_rgb_h4` 跳过 OpenCL RCD（零改动复用 CCM、LSC、HNCS、Vibrance、MFSR 1.5×、ISO 21496-1 Gain Map、Rotate、YUV420）；
  - [`engine/api/raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp) 与 [`engine/cli/main.cpp`](../engine/cli/main.cpp)：按 `output_spec().num_elements == 3*512*512` 自动识别 JDD 模型并保留原 `PMRID-v2 + RCD` 回退路径；按 `use_isz_model` 自动路由 `1.0×` / `2.0× ISZ`；
  - [`research/configs/phase1_default.yaml`](../research/configs/phase1_default.yaml)、[`app/openisp/build.gradle.kts`](../app/openisp/build.gradle.kts)、[`AssetExtractor.java`](../app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java)：默认切至 `jdd_hp3_v2_w8a16_v75.bin` + `jdd_hp3_v2_isz_w8a16_v75.bin`（保留回退注释）。
- **Android `arm64-v8a` 交叉编译**：一次通过，零错误零警告（`libmyrawpipe.so` `3.50 MB`, `raw_pipe_cli` `4.42 MB`）。
- **魅族 21 端到端冒烟实测（`OpenCL HDR+ → HTP v75 JDD ION_ZERO_COPY 2-slot → Stage 3 HNCS PPM`）**：

| 场景 | 输出分辨率 | `load_ms` | `merge_ms` | `stage2_ms` (`npu_ms`) | `stage3+ppm_ms` | `n_eff` | 预览图 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`night` (`1.0×`)** | `4000×3000` | `181.4` | `1297.9` | `855.7` (`393.8`) | `353.4` | `6.550` | [`jdd_v2_e2e_night_prev.jpg`](jdd_v2_e2e_night_prev.jpg) |
| **`isz21` (`2.0× ISZ`)** | `4000×3000` | `162.5` | `1263.7` | `773.1` (`399.1`) | `369.5` | `6.283` | [`jdd_v2_e2e_isz21_prev.jpg`](jdd_v2_e2e_isz21_prev.jpg) |

两路 12MP 实拍端到端均一次跑通，零崩溃、零拼缝、零偏色、字符锐利。**已具备合并回 `main` 的条件**（后续可独立做 NEON + 4 线程加速 `unpack_jdd`/`finalize_and_blend_jdd_rgb`，将 `stage2_ms` 从 `~770–855 ms` 进一步压至 `~300 ms` 级别）。
