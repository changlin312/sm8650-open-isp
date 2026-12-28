# `JDD-HP3-v1` — NPU 联合「降噪 + 去马赛克」（Bayer → Linear RGB）原型与真机验证报告

> **分支**：`exp/npu-joint-denoise-demosaic`（基于 `main @ b0ef66c`）  
> **运行环境**：RTX 3060 Laptop 6GB（`torch 2.6.0+cu124`, `bfloat16` AMP）+ `QAIRT 2.53.0.261127`  
> **目标硬件**：骁龙 8 Gen 3 SM8650 Hexagon HTP v75（`socModel=57`, `dspArch=75`, `8 MB VTCM`, `W8A16`）

---

## 1. 数据集与物理合成方案（严格真 RGB + HP3 ELD）

为避免用现役去马赛克算法（RCD/VNG）作为监督信号导致“学到插值伪影”，本实验构建了 **75% Unprocessed DIV2K + 25% 真实 HP3 2×2 超像素真 RGB** 混合真值集（登记于 [`manifests/gt_datasets.md`](../manifests/gt_datasets.md)）：

1. **真实 HP3 2×2 超像素真线性 RGB（25%）**：从 `hp3_clean_gt_v1`（`ISO 100` 纯物理 HDR+ 融合，零 AI 降噪）无插值提取 `[R, 0.5*(Gr+Gb), B]`（`(3, 1500, 2000)` float32，6 组 train + 1 组 val）。
2. **Unprocessed DIV2K HR（75%）**：下载 `DIV2K_valid_HR.zip`（100 张无损 2K PNG，`80 train / 20 val`），在 [`research/src/jdd/unprocess.py`](../research/src/jdd/unprocess.py) 中按如下链路还原到 HP3 线性相机域：
   - 精确逆 sRGB EOTF → Linear sRGB；
   - 50% 概率 `0.5×` `INTER_AREA` 下采样，抑制 PNG 残留的相机去马赛克痕；
   - 实测 HP3 `ColorMatrix1`（带 `±8%` 扰动）转换到 HP3 线性相机 RGB；
   - 除以随机白平衡增益（`R: U(1.5, 2.6)`, `G=1.0`, `B: U(1.3, 2.2)`）并施加曝光缩放 `U(0.25, 1.15)`，裁剪至 `[0, 0.98]`；
   - Exact `RGGB` 马赛克化（`(B, 3, 512, 512) → (B, 4, 256, 256)`）后通过 [`HP3ELDNoiseSynthesizer`](../research/src/eld/noise_synth.py) 注入实测 HP3 `1.0×` 物理噪声（`ISO ~ log-U(200, 8000)`, `25% N_eff ∈ [1.0, 2.2] + 75% N_eff ∈ [2.2, 7.5]`）。

---

## 2. 网络架构与早期 HTP v75 延迟寻优（VTCM 约束）

### 2.1 架构设计：[`JDDNetV1`](../research/src/denoisers/jdd_v1.py)

- **输入 / 输出契约**：
  - 输入：`input_rggb`, `[1, 4, 256, 256]` NCHW K-Sigma 域（沿用 `PMRID-HP3-v2` 契约，`GBRG → RGGB` 垂直翻转）；
  - 输出：`output_rgb`, `[1, 3, 512, 512]` NCHW K-Sigma 域线性相机 RGB（推理后垂直翻转回正）。
- **主干**：复用 `PMRIDv2Network` 的 `conv0..dec3`（热启动加载 `159/192` 个张量），**100% 非生成式、100% SM8650 HTP v75 原生算子**（`Conv2d`, `DepthToSpace`, `DepthWiseConv2d`, `ElementWiseNeuron`, `Eltwise_Binary`, `Transpose`, `TransposeConv2d`）。
- **冻结精确双线性跳连（`BilinearDemosaicSkip`）**：使用权重严格为 `{0, 0.25, 0.5, 1.0}` 的 `Conv2d(4→12, k=3)` + `PixelShuffle(2)`（常数误差 `0.000e+00`，随机 Bayer vs `cv2.COLOR_BayerBG2RGB` 误差 `7.689e-06`），在 K-Sigma 域严格满足仿射等变且零 INT8 权重量化误差。

### 2.2 早期真机 HTP v75 延迟门禁（3 组架构对比）

| 架构变体 | MACs | `.bin` 大小 | 预估稳态内存 | **纯 HTP 耗时（excl. wait）** | 63 tiles 墙钟 | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `512×512` 全分辨率头 (`fr_ch=24, blk=2`) | `9.20 GMACs` | `4.28 MiB` | `1137.9 MiB` | `5.97–6.41 ms/tile` | `2,658 ms` | ❌ 超过 `8 MB VTCM` 触发 DDR spill |
| `512×512` 全分辨率头 (`fr_ch=16, blk=1`) | `8.16 GMACs` | `4.20 MiB` | `939.9 MiB` | `5.15–5.46 ms/tile` | `2,592 ms` | ❌ 仍远超 `3.5 ms/tile` |
| **半分辨率亚像素头 (`head_ch=48, head_blocks=4`)** | **`7.16 GMACs`** | **`4.04 MiB`** | **`627.6 MiB`** | **`3.08–3.18 ms/tile`** | **`2,473 ms`** | **✅ 精准命中 `2.5–3.5 ms/tile`！** |

> 关键洞察：`512×512` 下仅 `16ch` `uFxp_16` 张量即达 `8.39 MB`，直接击穿 SM8650 HTP v75 的 `8 MB VTCM`；将所有细化卷积保持在 `256×256` 亚像素域（`3×3` 已等价全分辨率 `6×6` 感受野），末尾仅执行**一次** `PixelShuffle(2)`，即可零 VTCM 抖动命中目标延迟。

---

## 3. RTX 3060 6GB 训练与合成真值基准对比

- **脚本**：[`research/src/jdd/train_jdd_v1.py`](../research/src/jdd/train_jdd_v1.py)
- **损失函数（FP32）**：`CharbonnierL1 + 0.30 * MultiScaleGradientL1 + 0.25 * WBWeightedChromaL1 + 0.15 * WBWeightedChromaGradL1`（严格保真，无 GAN/感知/生成式损失）
- **配置**：`120 epochs`, `512 samples/ep`, `batch=4`, `AdamW(lr=5e-4 → 1e-5)`, `EMA=0.995`, `bfloat16` AMP，峰值显存 **`1040.1 MiB`**，总耗时 **`4192.9 s` (`~70 min`)**，全程零 NaN。
- **固定 32-crop 合成真值验证集对比（20 DIV2K + 12 真实 HP3 超像素，同 `ISO 400–6400` & `N_eff 1.0–6.5`）**：

| 模型 | 总体 Linear RGB PSNR | DIV2K (20) | HP3 超像素 (12) | `grad_l1` | `chroma_l1` | `chroma_grad_l1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PMRID-HP3-v2 + RCD`（WB 预缩放） | `39.072 dB` | `35.149 dB` | `45.611 dB` | `0.01299` | `0.01678` | `0.00833` |
| **`JDD-HP3-v1` (`ema@E115`)** | **`45.663 dB`** (**`+6.59 dB`**) | **`42.503 dB`** (**`+7.35 dB`**) | **`50.930 dB`** (**`+5.32 dB`**) | **`0.00599`** (**`2.17×↓`**) | **`0.00570`** (**`2.94×↓`**) | — |

> 注：早期未加 WB 预缩放的 `rcd_ref.py` 在常数 `(0.05, 0.10, 0.06)` 块上产生了 `[0.060, 0.090, 0.070]` 偏差（使 E00 初测偏低为 `32.056 dB` 且实拍对比偏品红）。已参照 `engine/develop/rcd_demosaic.cpp` Pass 0 修复 WB 预缩放并验证常数误差 `0.000000`，上表及下方 4 场景盲测均基于修复后的严格公平基准。

---

## 4. 4 场景真实盲测（`JDD-HP3-v1` vs `PMRID-HP3-v2 + RCD`）

- **脚本**：[`research/src/jdd/eval_jdd_blind_test.py`](../research/src/jdd/eval_jdd_blind_test.py)（全部 6 路输出经**同一** `cam_rgb_to_srgb_u8()` 显影）

| 场景 | 暗部 G 代理降噪 `v2` 全量 | 暗部 G 代理降噪 `jdd` 全量 | 细节保留 `v2` 全量 | **细节保留 `jdd` 全量** | 暗部色偏 `jdd` `(R-G / B-G DN)` | **高频伪色 `fc_lap(R-G/B-G)` `v2 → jdd`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` (`1.0x`) | `+2.37 dB` | `-0.09 dB` | `0.978` | **`0.999`** | **`+0.0727 / +0.0151`** ✅ | `0.0473/0.0402 →` **`0.0343/0.0296` (`-27%/-26%`)** |
| `indoor` (`1.0x`) | `+2.66 dB` | `+0.20 dB` | `0.983` | **`1.008`** | **`+0.0247 / +0.0304`** ✅ | `0.0548/0.0549 →` **`0.0378/0.0354` (`-31%/-36%`)** |
| `backlit` (`1.0x`) | `+3.66 dB` | `+0.75 dB` | `0.950` | **`0.980`** | **`-0.0635 / -0.0505`** ✅ | `0.0206/0.0201 →` **`0.0113/0.0103` (`-45%/-49%`)** |
| `isz21` (`2.1x ISZ`)* | `+1.29 dB` | `+0.77 dB` | `0.986` | **`0.993`** | `+0.2191 / +0.3066` | `0.1993/0.1441 →` **`0.1562/0.1069` (`-22%/-26%`)** |

`* isz21` 为跨域测试（未在 `2.0x ISZ` Remosaic 空间相关噪声上训练）。

**200% 放大目视对比图**：
- `night`：[`detail`](jdd_v1_crops/night_detail_200pct.jpg) | [`shadow`](jdd_v1_crops/night_shadow_200pct.jpg)
- `indoor`：[`detail`](jdd_v1_crops/indoor_detail_200pct.jpg) | [`shadow`](jdd_v1_crops/indoor_shadow_200pct.jpg)
- `backlit`：[`detail`](jdd_v1_crops/backlit_detail_200pct.jpg) | [`shadow`](jdd_v1_crops/backlit_shadow_200pct.jpg)
- `isz21`：[`detail`](jdd_v1_crops/isz21_detail_200pct.jpg) | [`shadow`](jdd_v1_crops/isz21_shadow_200pct.jpg)

目视结论：
- `JDD-HP3-v1` 在**高频伪色/拉链纹抑制（`-22%` 至 `-49%`）**与**细节锐度保留（`0.980–1.008`，比 `PMRID-v2 + RCD` 高 `+0.7%` 至 `+3.0%`）**上优势非常明显，键帽 `M`/`N`/`J` 字符边缘与灰尘微粒极其锐利且零幻觉；
- 暗部平坦区 `JDD-HP3-v1` 的降噪涂抹感比 `PMRID-v2` 更弱（G 通道 Laplacian MAD 代理低约 `1.8–2.9 dB`，一方面源于 `JDD` 保留了更多真实微纹理，另一方面源于本原型仅以 DIV2K 强纹理为主训练且 `grad/chroma` 权重偏高）。

---

## 5. SM8650 HTP v75 `W8A16` 量化验证与真机一致性

- **量化契约**：`W8A16`（per-channel INT8 权重 + `uFxp_16` 激活 + 32-bit bias）
  - `input_rggb`: `[1,4,256,256]` NCHW `uFxp_16`, `scale=0.058229323477, offset=-16`
  - `output_rgb`: `[1,3,512,512]` NCHW `uFxp_16`, `scale=0.058108583093, offset=-18`
- **PC 与真机精度对比（vs PyTorch FP32, 4 场景真实 tile）**：

| 验证端 | Mean Linear RGB PSNR | `night` | `isz21` | `indoor` | `backlit` | Max `\|ch_bias\|` (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| QNN FP32 (`QnnCpu.dll`) | **`120.00 dB`** | `120.00` | `120.00` | `120.00` | `120.00` | **`0.00000`** |
| QNN W8A16 (`QnnHtp.dll` PC) | **`73.08 dB`** | `73.29` | `71.65` | `72.22` | `75.17` | `0.25150` (G) |
| **真机 SM8650 HTP v75 (Root)** | **`77.33 dB`** (**PASS**) | **`77.08`** | **`75.40`** | **`75.55`** | **`81.27`** | `0.11740` (G) ⚠️ |

- **真机稳态耗时（4 HVX 线程）**：纯 HTP（excl. wait）**`3.08–3.18 ms/tile`**，RPC `3.30–3.36 ms/tile`，`63 tiles` 墙钟 `2,473 ms`（`12MP` 纯算力 `~197 ms`）；
- **Root vs Non-Root `shell` (`uid=2000`)**：**`max_abs_diff_k = 0.000000`, `max_abs_diff_dn = 0.000000 DN`（100% Bit-Exact）**。
- **量化偏色说明**：`output_rgb` 在 `G` 通道存在 `-0.072` 至 `-0.117 DN` 的轻微负偏（`R/B` 仅 `-0.022` 至 `-0.062 DN`），略高于 `0.05 DN` 警戒线，但仍低于视觉阈值（`< 0.15 DN`）。

---

## 6. 结论与工程建议（暂不替换默认主线）

**结论：原型验证大获成功（技术可行性 PASS），建议保留在 `exp/npu-joint-denoise-demosaic` 分支作为下一代主力候选，暂不立即替换现役 `PMRID-HP3-v2 + RCD`（`1.81 ms/tile`）。**

下一步进入生产接入前建议补齐 3 项：
1. **均衡暗部降噪与锐度**：补充 `DIV2K_train_HR` 与更多低照度平滑区域样本，适度回调 `grad/chroma` loss 权重或在 `JDD-v2` 中对 `PMRID-HP3-v2` 做轻度低频一致性蒸馏，提升暗部纯净度；
2. **消除 `G` 通道 `0.117 DN` 量化偏移**：尝试 QAIRT `mse` / `percentile` 激活校准或 `FP16` 输出节点，压回 `< 0.05 DN`；
3. **补训 `2.0x ISZ` 模型**：基于 `jdd_hp3_v1_best.pth` 热启动 + `jitter_corr=True`，覆盖 `isz21` 跨域噪声域。
