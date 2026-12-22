# 数据契约（Data Contract）— 冻结规范 v1.0

> **状态**：`FROZEN (v1.0 — 2026-12-21)`（已通过 Phase 1 盲测、Phase 2B HTP v75 基准及 Phase 2C 端侧 C++ 异构真机闭环验证）  
> 本文件统一 PC 离线管线（`research/`）与手机端 C++ 引擎（`engine/`）之间的每一个数值定义，避免“PC 正常、真机偏色/发灰/涂抹”。

---

## 1. 传感器与 RAW 采集契约（`1×` 与 `2.1× ISZ` 实拍 DNG 已核验）

| 字段 | 1× 模式（实拍 DNG） | 2.1× ISZ 模式（实拍 DNG） | 备注 |
| :--- | :--- | :--- | :--- |
| 分辨率（RAW 有效区） | **`4000×3000`**（`ActiveArea=[0,0,3000,4000]`，`DefaultCropSize=[3984,2984]`） | **`4000×3000`**（`ActiveArea=[0,0,3000,4000]`，`DefaultCropSize=[3984,2984]`） | 请求 `2.1×` 时 HAL 回报 `zoomRatio=1.05` + 全画幅 `scalerCrop`，确认走 HP3 原生 `2.0×` ISZ；MaxRes 静态支持 `8000×6000` |
| 格式（RAW10 / RAW16） | 16-bit 无压缩 Bayer DNG（`24.03 MB/帧`，`Compression=1`） | 16-bit 无压缩 Bayer DNG（`24.03 MB/帧`，`Compression=1`） | 连拍帧间隔稳定 **`33.2–33.3 ms`**（30 fps），零 ZSL 重复帧 |
| CFA 排列 | **`GBRG`**（实拍 DNG 与静态元数据一致） | **`GBRG`**（实拍 DNG 已二次确认一致） | **1× 与 2.1× ISZ 均为 `GBRG`（非 `RGGB`）** |
| 黑电平（4 通道，动态） | `[64.0, 63.9375, 64.0, 63.9375]`（ISO 906） | `[64.0, 64.0, 64.0, 64.0]`（ISO 450） | 每帧从 `SENSOR_DYNAMIC_BLACK_LEVEL` 读取 |
| 白电平 | **`1023`**（10-bit） | **`1023`**（10-bit） | ISO 范围 `100~12800`（`maxAnalog=12800`） |
| 噪声配置（`NoiseProfile`） | ISO 906: `a=[9.79e-5, 1.65e-4, 7.96e-5]`, `b≈6.9e-7` | ISO 450: `a=[4.86e-5, 9.47e-5, 3.70e-5]`, `b≈6.5e-7` | DNG 与 `burst_meta.json` 逐帧携带 |
| 镜头阴影表（LSC） | `17×13` + DNG `OpcodeList2`（3,908 B GainMap） | `17×13` + DNG `OpcodeList2`（3,908 B GainMap） | 原样保留至输出 DNG（离线显影时应用） |
| HAL 处理关闭验证 | `NR=0, EDGE=0, HOT_PIXEL=0` | `NR=0, EDGE=0, HOT_PIXEL=0` | 曝光漂移 `0.07%`（1×）/ `0.01%`（2.1×），完全锁死 |

---

## 2. 预处理与模型输入/输出契约（FROZEN）

- **选定主力模型**：**`PMRID_HP3_ELD v1`**（Context Binary：`local_data/qnn_binaries/pmrid_hp3_eld_v1_w8a16_v75.bin`，`1.76 MiB`，SM8650 `socModel=57` / `dspArch=75`）
- **量化精度**：**`W8A16`**（INT8 per-channel 权重 + **`uFxp_16` 激活值**；**严禁 RAW 激活值全 INT8**）
  - 输入 tensor：`input_rggb`, `[1, 4, 256, 256]` NCHW `uFxp_16`, `scale=0.05798729136586189`, `offset=-16`
  - 输出 tensor：`output_rggb`, `[1, 4, 256, 256]` NCHW `uFxp_16`, `scale=0.05812365189194679`, `offset=-20`
  - 量化/反量化：`u16 = clip(round(x_k / scale - offset), 0, 65535)`，`x_k = (u16 + offset) * scale`
- **通道排布与相位对齐**：
  - Stage 1 内部：`pack_bayer_4ch` 规范 4 通道 `[R, Gr, Gb, B]`（`GBRG`: `[p10, p00, p11, p01]`）
  - Stage 2 模型域：每 tile 执行 **`GBRG → RGGB` 垂直翻转**（`row = tile_size - 1 - r`，零边缘裁剪），再打包为 `[1, 4, 256, 256]` NCHW；推理后逆翻转回 `GBRG`
- **黑电平扣除与归一化**：Stage 1 **前**逐 CFA 扣除 `black_level[0..3]` 并除以 `max(1, white_level - mean(black_level))`，裁剪至线性 `[0, 1]`
- **白平衡增益预乘**：**否**（保持线性相机原生增益，避免高光色偏）
- **HP3 `1.0x` 实测 ELD 噪声模型与多帧折算**：
  - 参数清单：[`manifests/hp3_eld_noise_profile_1.0x.json`](../manifests/hp3_eld_noise_profile_1.0x.json)（`scale_dn=959.0`, `k_slope=1.3582975e-4`, `k_int=-7.7336457e-4`, `sigma_pre_e=1.4499292`, `sigma_post_dn=0.8933361`）
  - 多帧融合后噪声折算（`N_eff >= 1.0`）：
    - $K_{\text{eff}} = K(ISO) / N_{\text{eff}}$, $\sigma_{\text{read,eff}}^2 = \sigma_{\text{read}}^2(ISO) / N_{\text{eff}}$
    - `KSigma`（`anchor_iso = 1600.0`, `inp_scale = 256.0`）：
      - `cvt_k = K_a / K_eff`
      - `cvt_b = (var_eff / K_eff^2 - var_a / K_a^2) * K_a`
      - 正变换：`x_k = (x_01 * scale_dn * cvt_k + cvt_b) / scale_dn * inp_scale`
      - 逆变换：`x_01 = ((x_k / inp_scale * scale_dn) - cvt_b) / cvt_k / scale_dn`

---

## 3. Overlap-Tile 分块与羽化契约（FROZEN）

- **Stage 1（HDR+ 频域维纳融合）**：4ch 半分辨率域 `tile_size = 32`（全分辨率 `64×64`），`tile_stride = 16`（50% 重叠），4 层平均池化金字塔，`search_radius = 4`（粗层）/ `2`（细层），`wiener_c = 8.0`，`max_shift = 64`
- **Stage 2（HTP v75 Overlap-Tile 降噪）**：
  - **Tile 尺寸**：**`512 × 512`** 全分辨率 Bayer（`256 × 256 × 4` 半分辨率）
  - **重叠边界（Overlap）**：**`32 px`**（步长 **`480 px`**）
  - **坐标对齐规则**：左上角 `(y, x)` **强制为 2 的倍数**（`4000×3000` 填充至 `4352×3392` → **`7 × 9 = 63 tiles`**）
  - **边界填充策略**：`reflect`（匹配 `numpy.pad(..., mode="reflect")`，零黑边、零相位错位）
  - **羽化权重窗**：2D 升余弦斜坡窗（`0.5 - 0.5 * cos(π * (i + 0.5) / overlap)`，下限 `1e-4`）

---

## 4. 残差混合与 DNG 交付契约（FROZEN）

- **残差混合公式**：`Final = (1 - α) * GPU_Merged + α * NPU_Denoised`
- **默认 `α` 策略**：按 **`2×2` Bayer quad 均值亮度**计算 `α`（同一 quad 内 4 像素共享同一 `α`，零色度伪影）：
  - `alpha_shadow = 0.85`（`luma <= 0.04`）
  - `alpha_highlight = 0.15`（`luma >= 0.35`），中间线性插值
  - 支持 `--full-ai`（`α = 1.0`）用于客观精度对照
- **输出格式**：16-bit 无压缩满量程 Bayer DNG（数值映射 `round(clip(v, 0, 1) * 65535)`），克隆源帧完整元数据并将 IFD0 与 Raw SubIFD 的 `BlackLevel` 置 `0`、`WhiteLevel` 置 `65535`
- **验证基线**（魅族 21 真机 Non-Root `shell`）：
  - 12MP DNG 往返（C++ ↔ Python）：**`max_abs_diff = 0.000000e+00`**
  - Stage-2 12MP vs PC PyTorch FP32：**`78.57 dB` PSNR**, `MAE = 0.0689 DN`
  - Adreno 750 OpenCL HDR+ vs PC CUDA：**`63.63 dB` PSNR**, `MAE = 0.0219 DN`, `N_eff = 6.514`（PC `6.51`）
  - 完整 E2E 自适应 vs PC：**`64.06 dB` PSNR**, `MAE = 0.0848 DN`
