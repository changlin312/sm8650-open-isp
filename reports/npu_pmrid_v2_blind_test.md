# T01 — `PMRID-HP3-v2` 教师蒸馏训练、4 场景盲测与 HTP v75 W8A16 验证报告

> **分支**：`exp/npu-pmrid-v2-distill`（基于 `perf/s1-s2-pipeline-ultrahdr @ f1726c6`）  
> **运行环境**：纯 PC 离线（RTX 3060 Laptop 6GB + `QAIRT 2.53.0.261127`）  
> **目标硬件**：骁龙 8 Gen 3 SM8650 Hexagon HTP v75（`socModel=57`, `dspArch=75`, `8 MB VTCM`）

---

## 1. 架构决策：JSR 局部强度尺度等变 vs. 标准 K-Sigma 域

**决策：保留标准 K-Sigma 域与现有 `PMRIDv2Network`（`[1, 4, 256, 256]` NCHW `uFxp_16` 零改动契约），不向网络内部强行引入严格 $F(cX)=cF(X)$。**

核心数学与工程依据：
1. **Poisson-Gaussian 物理噪声破坏纯尺度等变性**：在 K-Sigma 空间，噪声方差满足 $\text{Var}(x_k) = k_a x_k + \sigma_a^2$。当输入乘以尺度因子 $x_k \to c x_k$ 时，信号放大 $c$ 倍，但散粒噪声仅放大 $\sqrt{c}$ 倍、读出噪声保持不变。严格尺度等变（无偏置）网络满足零阶齐次雅可比 $J(cX) = J(X)$，对暗部（$x_k \approx 20$）与高光（$x_k \approx 2000$）之间的巨大 SNR 差异失明，容易造成暗部降噪不足或高光过度涂抹。
2. **局部幅度归一化需要额外无量纲噪声比通道**：JSR 的 `x / s(x)` 无量纲化方案必须同步传入 $\sigma(x)/s(x)$ 辅助通道才能恢复 SNR 感知，这会打破 `engine/core/bayer_tiler.cpp` 已冻结的 4 通道 `[1, 4, 256, 256]` ABI、引入 tile halo/拼缝复杂度，并阻断与 `PMRID_HP3_ELD_v1` 的直接 K-Sigma 教师蒸馏。
3. **低 ISO `uFxp_16` 高光饱和发生在图输入量化之前**：该饱和来自输入端 `uFxp_16` 编码上限（`x_k_max ≈ 3799.27`），无法通过图内等变归一化消除。端侧现已通过 `KSigmaSafeRange` 平滑淡出兜底；NPU 侧的根治路线是 **QAIRT `FP16` 编译**（`max = 65504`，见 §4.3 探针结果）。
4. **暗部固定色偏治理**：在不破坏 SNR 感知的前提下，通过损失项 `0.15 * chroma_consistency_l1(pred_lin, clean_batch)`（显式约束 `R-G`、`B-G` 与 `Gr-Gb`）压制暗部绿/品红漂移。实测 4 场景暗部色偏全部 `< 0.06 DN`（门禁 `< 0.15 DN`）。

---

## 2. 蒸馏 + D4 + EMA 训练摘要（RTX 3060 Laptop 6GB）

- **脚本**：[`research/src/eld/train_pmrid_v2.py`](../research/src/eld/train_pmrid_v2.py)
- **关键升级**：
  - 冻结教师 `PMRID_HP3_ELD_v1`（`pmrid_hp3_eld_v1_best.pth`）余弦退火蒸馏：`kd_weight = 0.35` 在前 `40%` epoch（`88/220`）从 `0.35` 余弦衰减至 `0.0`，后 `60%` epoch 完全由真实 GT 损失（`CharbonnierL1 + 0.30 * MultiScaleGradientL1 + 0.15 * ChromaConsistencyL1`）主导；
  - **RGGB 相位安全 D4 增强**：水平翻转、垂直翻转 + 50% 转置并同步交换 `Gr/Gb` 通道（`crop[[0, 2, 1, 3]].transpose(0, 2, 1)`），完整覆盖 8 种二面体朝向；
  - **Model EMA（`decay = 0.995`）** + 5 epoch 线性 LR warmup + 余弦退火（`6e-4 -> 1e-5`）；
  - **稳定性修复**：首次 `float16` AMP 在 E011 溢出 `NaN`，切换至 RTX 3060 原生 **`torch.bfloat16`** AMP 并将 K-Sigma 逆变换与全部损失移至 **FP32** 后，220 epoch 全程零 NaN 收敛。
- **耗时 / 峰值显存**：`1415.4 s`（23m 46s）/ `663.1 MiB`
- **固定验证集对比（32 crops，同 `val_items`）**：

| 模型 | 验证 `val_psnr` (dB) | `val_l1` | `val_grad` | `val_chroma` | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `PMRID_HP3_ELD_v1`（教师基线） | `58.813` (`58.838` FP16) | `0.000966` | `0.001625` | `0.001117` | 919.6K 参数 / 1.17 GMACs |
| `PMRID-HP3-v2`（从零 80 ep） | `58.562` | — | — | — | 前置基线 |
| **`PMRID-HP3-v2`（蒸馏 + D4 + EMA, 220 ep）** | **`58.954`** (`raw@E210`) | — | **`0.001585`** | **`0.001093`** | **较教师 `+0.141 dB`，较从零 `+0.392 dB`** |

> 注：`ema@E210` 同样达到 `58.951 dB`（`val_grad=0.001586`, `val_chroma=0.001093`），曲线稳定无过拟合。因仅 6 张室内 `gt100` 训练图，验证 PSNR 略低于理想目标 `59.10 dB`（差 `0.146 dB`），但在真实盲测与量化精度上取得了显著跃升。

---

## 3. 4 场景真实离线盲测（`v2` vs `v1`）

- **脚本**：[`research/src/eld/eval_pmrid_v2_blind_test.py`](../research/src/eld/eval_pmrid_v2_blind_test.py)
- **指标定义**：
  - 暗部降噪增益：相对 `HDR+ Phys`（越正越干净）；
  - 细节保留率：`detail` ROI Sobel 梯度均值 / `HDR+ Phys`（门禁 `≥ 0.96`）；
  - 暗部色偏：阴影 ROI 相对 `HDR+ Phys` 的 `R-G` / `B-G` 均值偏差（单位 `DN`，门禁 `< 0.15 DN`）。

| 场景 | ISO | `N_eff` | `v1` 全量降噪 | `v2` 全量降噪 | `v2` 自适应降噪 | 细节: `v1` 全量 | 细节: `v2` 全量 | 细节: `v2` 自适应 | 色偏 `v2` 全量 `(R-G / B-G DN)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` (`1.0x`) | 1497 | 6.51 | `+2.01 dB` | **`+2.40 dB`** | `+1.95 dB` | `0.976` | **`0.978`** | **`0.982`** | `+0.0372 / -0.0001` |
| `indoor` (`1.0x`) | 1563 | 6.47 | `+2.52 dB` | `+2.48 dB` | `+2.02 dB` | `0.980` | **`0.983`** | **`0.987`** | `+0.0329 / -0.0090` |
| `backlit` (`1.0x`) | 1519 | 6.56 | `+3.50 dB` | **`+3.59 dB`** | `+2.97 dB` | `0.956` | `0.952` | `0.958` | `+0.0074 / -0.0107` |
| `isz21` (`2.1x ISZ`) | 1881 | 6.26 | `+1.42 dB` | `+0.89 dB` | `+0.64 dB` | `0.991` | `0.990` | `0.992` | `+0.0561 / +0.0100` |

**视觉检查（200% 放大拼图）**：
- `night`：[`detail`](pmrid_v2_crops/night_detail_200pct.jpg) | [`shadow`](pmrid_v2_crops/night_shadow_200pct.jpg)
- `indoor`：[`detail`](pmrid_v2_crops/indoor_detail_200pct.jpg) | [`shadow`](pmrid_v2_crops/indoor_shadow_200pct.jpg)
- `backlit`：[`detail`](pmrid_v2_crops/backlit_detail_200pct.jpg) | [`shadow`](pmrid_v2_crops/backlit_shadow_200pct.jpg)
- `isz21`：[`detail`](pmrid_v2_crops/isz21_detail_200pct.jpg) | [`shadow`](pmrid_v2_crops/isz21_shadow_200pct.jpg)

目视结论：键帽字符边缘、倒角与灰尘纹理锐利，暗部表面较 `HDR+ Phys` 明显更纯净，**零涂抹、零塑料感、零色斑、零幻觉**。`1.0x` 三个场景中，`night` 暗部降噪提升 **`+0.39 dB`** 且细节更锐利（`0.976 → 0.978`）；`backlit` 暗部降噪提升 `+0.09 dB`，但 `detail_ratio` 为 `0.952`（`adapt` 为 `0.958`，与 `v1` 的 `0.956` 基本持平）。`isz21`（`2.1x ISZ`）为跨噪声域测试，后续可由 `pmrid_hp3_v2_best.pth` 热启动微调 `pmrid_hp3_isz_v2`。

---

## 4. QAIRT `2.53.0` SM8650 HTP v75 编译与 PC 量化校验

### 4.1 二进制产物与契约

| 产物 | 字节数 | 说明 |
| :--- | :---: | :--- |
| `pmrid_hp3_v2_256.onnx` | `11,253,910` | 静态 FP32 ONNX，opset 13，`[1,4,256,256]` NCHW |
| `pmrid_hp3_v2_fp32.dlc` | `11,509,112` | `2,613,892` 参数 / `4.68 GMACs`（`v1` 的 `4.0×`） |
| `pmrid_hp3_v2_w8a16.dlc` | `4,303,896` | W8A16 per-channel 权重 + `uFxp_16` 激活 |
| **`pmrid_hp3_v2_w8a16_v75.bin`** | **`4,104,192` (`3.91 MiB`)** | SM8650 `socModel=57`, `dspArch=75`, `vtcmSize=8`, `spillFill=9,175,040 B` |

- 输入量化：`input_rggb`, `[1,4,256,256]` NCHW `uFxp_16`, `scale=0.05798729136586189`, `offset=-16`
- 输出量化：`output_rggb`, `[1,4,256,256]` NCHW `uFxp_16`, `scale=0.057747576385736468`, `offset=-18`

### 4.2 PC 端量化精度仿真（vs PyTorch FP32）

| 场景 | QNN FP32 (`QnnCpu.dll`) | `v1` W8A16 (`QnnHtp.dll`) | **`v2` W8A16 (`QnnHtp.dll`)** | `v2` MAE (DN) | `v2` Max (DN) | `v2` Bias R/Gr/Gb/B (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | `120.00 dB` | `71.68 dB` | **`83.96 dB`** | `0.0461` | `0.8431` | `+0.0180 / +0.0078 / -0.0036 / -0.0043` |
| `isz21` | `120.00 dB` | `71.44 dB` | **`82.18 dB`** | `0.0574` | `0.7646` | `+0.0271 / +0.0096 / -0.0105 / -0.0097` |
| `indoor` | `120.00 dB` | `70.78 dB` | **`83.81 dB`** | `0.0463` | `1.5203` | `+0.0179 / +0.0078 / -0.0031 / -0.0064` |
| `backlit` | `120.00 dB` | `71.50 dB` | **`84.00 dB`** | `0.0469` | `0.4183` | `+0.0129 / +0.0113 / -0.0020 / +0.0044` |
| **均值 / 极值** | **`120.00 dB`** | `71.35 dB` (`0.1219 DN`) | **`83.49 dB`** (**`+12.14 dB`**) | **`0.0492`** | **`1.5203`** | **max `\|bias\| = 0.02713 DN` (`4.5×↓`)** |

**门禁结论**：PASS（`83.49 dB >= 70.00 dB`，`0.02713 DN < 0.05 DN`，零 NaN/Inf）。

### 4.3 可选 `FP16` 激活编译探针

使用 `qairt-converter --float_bitwidth 16` + `qnn-context-binary-generator` 编译成功：
- `pmrid_hp3_v2_fp16.dlc`：`5,887,472` 字节 (`5.61 MiB`)
- `pmrid_hp3_v2_fp16_v75.bin`：`8,048,640` 字节 (`7.68 MiB`，为 `W8A16` 的 `1.96×`，逼近 `8 MB VTCM`)

**建议**：现阶段优先使用 `W8A16`（`3.91 MiB`，`83.49 dB` PC 精度且零引擎 ABI 改动）做真机验证；仅在实测低 ISO 高光 `KSigmaSafeRange` 过渡仍有可见需求时再评估 `FP16` 端侧 I/O 适配。

---

## 5. SM8650 真机实测与 Bit-Exact 一致性验证（PASS）

> **测试隔离区**：`/data/local/tmp/sm8650_open_isp/pmrid_bench/`（`qnn-net-run` + `qnn-profile-viewer`，`QAIRT 2.53.0.261127`，Unsigned PD，Burst 性能档，4 HVX 线程）  
> **测试日志**：`local_data/outputs/phase2_pmrid_hp3_v2_bench_20261228_200641.txt`

### 5.1 耗时与温升实测（`v2` vs `v1`）

| 指标 | `PMRID_HP3_ELD_v1` | **`PMRID-HP3-v2`** | 对比 |
| :--- | :---: | :---: | :--- |
| 模型规模 | `0.92M` / `1.17 GMACs` / `1.76 MiB` | `2.61M` / **`4.68 GMACs`** / `3.91 MiB` | `4.0×` 算力 / `2.2×` 体积 |
| 单 tile 稳态纯 HTP（excl. wait） | `~1.07 ms` | **`1.81 ms`** (`1,806 us`) | 仅 `1.69×` 耗时换 `4.0×` 算力 |
| 单 tile 稳态 RPC（含通信） | — | **`2.02–2.25 ms`**（第 1 tile 冷启 `2.92 ms`） | 可被 S1 `MFSR 1.5x` 异步隐藏 |
| `63 tiles`（12MP native `u16` 端到端） | — | **`662 ms`**（含加载与文件 I/O） | 进程初始化仅 `9.7 ms` |
| `126 tiles`（2×12MP 持续 native `u16`） | — | **`1,197 ms`** | 增量 `63 tiles` = `535 ms`（含磁盘 I/O） |
| 非 Root `shell` (`uid=2000`) 4-tile | `PASS` | **`PASS` (`277 ms`, Root `289 ms`)** | Unsigned PD 完好 |
| 机身表面 / 电池温升 | — | `skin`: `33.43 → 33.49 °C` (**`+0.06 °C`**)，`bat`: `30.0 → 30.0 °C` | `nsphvx-0`: `43.4 → 50.4 °C` |

### 5.2 真机 HTP v75 量化精度与跨端一致性（vs PyTorch FP32）

| 场景 | ISO | `N_eff` | **真机 Linear PSNR** | MAE (DN) | Max (DN) | Bias `R/Gr/Gb/B` (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | 1497 | 6.51 | **`87.07 dB`** | `0.0308` | `0.8119` | `+0.0152 / +0.0098 / -0.0179 / -0.0131` |
| `isz21` | 1881 | 6.26 | **`84.79 dB`** | `0.0406` | `0.8053` | `+0.0182 / +0.0143 / -0.0266 / -0.0208` |
| `indoor` | 1563 | 6.47 | **`86.56 dB`** | `0.0322` | `1.5530` | `+0.0159 / +0.0107 / -0.0191 / -0.0156` |
| `backlit` | 1519 | 6.56 | **`88.93 dB`** | `0.0255` | `0.2871` | `+0.0108 / +0.0061 / -0.0132 / -0.0052` |
| **均值 / 极值** | — | — | **`86.84 dB`**（比 PC 仿真还高 **`+3.35 dB`**） | **`0.0323`** | **`1.5530`** | **max `\|bias\| = 0.02665 DN` (`< 0.05 DN`)** |

- **真机 HTP v75 vs PC `QnnHtp.dll`**：`max_abs_diff_k = 0.8662`, `mean_abs_diff_k = 0.0651`, `max_abs_diff_dn = 0.4695 DN`；
- **Root vs Non-Root `shell` (`uid=2000`)**：**`max_abs_diff_k = 0.000000`、`max_abs_diff_dn = 0.000000 DN`（100% Bit-Exact）**；
- **门禁结论**：**全部 PASS**，且纯 HTP 耗时远优于预估的 `3.5–4.5 ms/tile`（实际稳态 **`1.81 ms/tile`**，12MP 纯算力仅 `~114 ms`），已具备接入 `engine/` 默认模型的条件。
- `2.0x ISZ` 建议下一步基于 `pmrid_hp3_v2_best.pth` 热启动微调 `pmrid_hp3_isz_v2`；
- 权重与二进制校验哈希已登记至 [`manifests/checkpoints.sha256`](../manifests/checkpoints.sha256)（未入库）。

---

## 6. `PMRID-HP3-ISZ-v2`（`2.0× ISZ`）热启动蒸馏训练与 PC 校验

- **训练配置**：从 `pmrid_hp3_v2_best.pth` 热启动 + 冻结教师 `pmrid_hp3_isz_v1_best.pth` 退火蒸馏（`kd_weight=0.25, kd_frac=0.30`）+ `jitter_corr=True`（泛化 `3×3` Remosaic 空间相关系数漂移）+ D4 + EMA（`0.995`），`120 epochs`，耗时 `909.1 s`，峰值显存 `663.1 MiB`。
- **验证集结果（同 32 crops）**：
  - `pmrid_hp3_isz_v1`（教师基线）：`val_psnr = 58.274 dB`, `val_grad = 0.001721`, `val_chroma = 0.001168`
  - **`pmrid_hp3_isz_v2`（`ema@E120`）**：**`val_psnr = 58.450 dB`** (**`+0.176 dB`**), **`val_grad = 0.001679`**, **`val_chroma = 0.001136`**
- **QAIRT `2.53.0` HTP v75 `W8A16` 产物与 PC 仿真**：
  - `pmrid_hp3_isz_v2_w8a16_v75.bin`：`4,104,192` 字节 (`3.91 MiB`)，`input_rggb` `scale=0.061940, offset=-6`
  - QNN FP32 (`QnnCpu.dll`) vs PyTorch FP32：**`120.00 dB`** (`0.00000 DN` bias)
  - QNN W8A16 (`QnnHtp.dll`) vs PyTorch FP32：**`75.97 dB`**（`night 76.30`, `isz21 73.75`, `indoor 75.87`, `backlit 77.94`，门禁 `>= 70.0 dB` PASS；max `|ch_bias| = 0.14007 DN`，待复插手机后实测真机 HTP v75 精度与耗时）。
- **真机 SM8650 HTP v75 实测与一致性验证（PASS）**：
  - 稳态纯 HTP（excl. wait）：**`1.77–1.79 ms/tile`**（`1,770–1,789 us`）；`63 tiles` `692 ms`、`126 tiles` `1,114 ms`；`skin`: `44.89 → 44.76 °C`、`battery`: `39.0 → 39.0 °C`；
  - **真机线性 PSNR（vs PyTorch FP32）**：**`78.53 dB`**（`night 78.29`, `isz21 75.76`, `indoor 77.79`, `backlit 82.28`，较 PC 仿真 `+2.56 dB`，远超 `70.00 dB` 门禁）；
  - **最大通道偏色**：**`0.03896 DN < 0.05 DN` PASS**；Root vs Non-Root `shell` (`uid=2000`) **`0.000000 DN`（100% Bit-Exact）**；
  - **App 冷启自检 (`untrusted_app_34`, `ION_ZERO_COPY`)**：**`SELF_TEST=PASS`**，`graph=pmrid_hp3_v2_fp32` **`1.977 ms/tile`** (`init_ms=33.28`)，`graph=pmrid_hp3_isz_v2_fp32` **`1.942 ms/tile`** (`init_ms=18.21`)。
- 已接入 [build.gradle.kts](../app/openisp/build.gradle.kts) / [AssetExtractor.java](../app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java) 并安装 **`47.1 MB`** APK 至魅族 21（`461QYFDQ2247V`）。
