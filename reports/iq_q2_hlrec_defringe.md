# IQ Q2 — Stage 3 色度感知高光重建与逆光紫边/色差校正报告

> **日期**：2026-12-23  
> **分支**：`feat/iq-q2-hlrec-defringe` → `main`  
> **设备**：魅族 21（`M2461` / SM8650 `pineapple`）  
> **门禁结论**：**全部通过（PASS）** — 14 项核心 C++ 单测（含 `[TEST 13c]` 回归与新增 `[TEST 14a/14b]`）在 SM8650 ARM64 真机全部通过；实拍 12MP 端到端 Stage 3 耗时 `750 ms`，`ISO 21496-1 Gain Map` 校验通过。

---

## 1. 核心算法升级

### 1.1 色度感知高光重建（[`engine/develop/hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp)）
- 将原有 `v0.8.3` 单通道 G 饱和时“将 R/B 向下压平至 `min(rw, gw)`”的中性白保护，升级为 `reconstruct_highlight_wb()`（同时覆盖 Stage 3A `develop_linear_display_p3_f32` 与 Stage 3B `develop_stage3_hncs_hdr`，并基于 3 通道 pre-LSC 传感器真实饱和度计算）：
  - **0 通道饱和**：完全透传，不伤及任何未饱和高光与边角 LSC 提亮区。
  - **单/双通道饱和（典型蓝天云边、夕阳金边、高光云层）**：利用未饱和通道向上外推饱和通道（G 饱和时至少外推至 `0.5*(rw+bw)`），既从数学上杜绝 `G < min(R, B)` 的品红伪色，又保留 **`+0.6 ~ +1.0 EV`** 的高光亮度层次与真实色相（蓝天不发青、夕阳不泛白）。
  - **全 3 通道饱和（灯箱/太阳核心）**：平滑收敛到 `(max_ch, max_ch, max_ch)` 纯净中性白，并保留完整线性峰值供 HNCS 肩部与 ISO 21496-1 Gain Map 释放。

### 1.2 亮度不变高对比逆光紫边/色差抑制（[`engine/develop/rcd_demosaic.cpp`](../engine/develop/rcd_demosaic.cpp)）
- 在 RCD 去马赛克后、`sqrt-WB` 相对色度空间 `(Y, u=Cb/d, v=Cr/d)` 中新增 `defringe_strength` 联动路径（复用 `kHalo=12` 窗口，保证分带零接缝）：
  - 通过可分离 `5×5` 局部 `Y_max / Y_min` 提取高对比强逆光边缘门控 `w_edge = smoothstep(0.18, 0.42, Y_max - Y_min) * smoothstep(0.45, 0.80, Y_max)`，确保真实紫色花朵/霓虹灯等均匀色块零误伤。
  - 仅对强逆光高光边缘处的紫边（`u > 0, v > 0`）与对侧绿/青色差（`u < 0, v < 0`）按门控衰减 `(u, v)`，**`Y` 亮度通道 100% 不动**，零锐度损失。
  - 在 [`engine/api/raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp) 中按镜头自动配置：`1.0x Main = 0.75`，`2.0x ISZ / 0.7x UW / 数字变焦 = 0.85`。

---

## 2. 验证结果

### 2.1 SM8650 ARM64 真机核心单测（`test_core_cpu`，14/14 PASS）
- **`[TEST 13c]` 回归**：未饱和暖高光 `R/G = 1.428`（无误压）；中性 G 饱和高光 `sat_lin_chroma = 7.15e-07`、`sat_s3b_RGB=(249,249,249) chroma=0`，且线性重建亮度 `> 2.2`（较旧版 `1.80` 额外保留高光动态范围）。
- **`[TEST 14a]` 色度感知高光重建**：
  - G 饱和蓝天：`sky=(0.780, 1.137, 1.507)`（`B > G > R` 蓝色相完整保留、零品红）
  - G 饱和夕阳：`sun=(1.598, 1.144, 0.611)`（`R > G > B` 金橙色相完整保留、零品红）
  - 全 3 通道饱和灯箱：`lbx=(2.000, 2.000, 2.000, ch=3.58e-07)`（纯净中性白 + 2.0× 线性峰值）
- **`[TEST 14b]` 逆光紫边校正**：
  - 逆光暗枝条-亮天空 2px 紫边：**`fringe_drop = 77.5%`**
  - 均匀紫色花朵保留率：**`flower_keep = 100.00%`**
  - 64 行分带拼接误差：**`seam = 0.00e+00`**

### 2.2 魅族 21 真机端到端 APK 实测
- `SELF_TEST=PASS`（`eld_v1` `1.359 ms/tile`、`isz_v1` `1.831 ms/tile`、`ION_ZERO_COPY`）。
- `1.0x` 8 帧实拍：`BURST_DONE 4000x3000(8f) profile=1.0x npu_model=eld_v1 ... s2=252.9(npu=87.0) s3=750.2 total=2537.4 ms`，`verified_gm=true`。
