# 三星 HP3 干净底片（GT）数据集清单与使用规范

> 所有 `.dng` / `.npy` 大文件均存放于 `.gitignore` 忽略目录 `local_data/raw_datasets/`，本清单仅记录来源、SHA-256 与**严格的使用边界**。

---

## 1. 主力纯物理干净底片：`hp3_clean_gt_v1`（可全像素用于训练/验证）

- **本地路径**：`local_data/raw_datasets/hp3_clean_gt_v1/`（`train/` 6 组 + `val/` 1 组）
- **来源**：专用 RAW 采集 App 连拍 `ISO 100` 室内场景，经纯物理 `HDR+` 融合（**零 Stage-2 AI 降噪**），已剔除 3 组翻拍屏幕。
- **使用策略**：**全像素有效**，可无限制用于训练损失（L1 / 梯度 / 色度）与固定验证集基准对比（`v1=58.813 dB` / `v2=58.954 dB`）。

---

## 2. 补充室外中高光纹理底片：`hp3_clean_gt_outdoor_supp`（⚠️ 必须掩膜使用）

- **本地路径**：`local_data/raw_datasets/hp3_clean_gt_outdoor_supp/`（`metadata.json` 同目录）
- **来源**：`2026-12-28` 下午学校室外，`SM8650 OpenISP` `1.0x` `HDR+` 拍摄（已剔除 6 张 `2.0x ISZ` 与 2 张 `ISO 200/500` 样本 `125550` / `125610`）。
- **强制使用边界（CRITICAL）**：
  - 在 `1.0x ISO 100` 下，引擎 `KSigmaSafeRange` 为 `[0.040, 0.062]`（见 `test_core_cpu [TEST 13a]`）；
  - **线性亮度 `> 0.062` 的像素完全绕过了 Stage-2 NPU**（纯多帧物理融合，无 AI 平滑污染），**适合作为室外高频纹理与中高光 GT 补充**；
  - **线性亮度 `< 0.065` 的暗部像素经过了 `PMRID_HP3_ELD_v1` 降噪**，后续训练接入本目录时，**必须按像素掩膜 `mask = (clean_lin >= 0.065)` 屏蔽暗部 loss**，防止将 `v1` 的暗部平滑先验蒸馏进新模型！

| 文件名 | 大小 (B) | ISO | 快门 (ms) | CFA | `mean_lin` | `p99_lin` | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `OPENISP_20261228_124337_1.0x_HDR.dng` | 24,029,460 | 100 | 1.07 | `GBRG` | 0.0428 | 0.1821 | `c90c136c575c0f0f82307fd7b1b94d5957b0b3dcdeded62a43ac6f538e6ccc77` |
| `OPENISP_20261228_124408_1.0x_HDR.dng` | 24,029,460 | 100 | 0.74 | `GBRG` | 0.0410 | 0.1380 | `67cb35598bc02b991a57e09f576e7974560a8e29cc38aa032002819d87121595` |
| `OPENISP_20261228_124438_1.0x_HDR.dng` | 24,029,460 | 100 | 0.84 | `GBRG` | 0.0470 | 0.2058 | `908aefd4729b3b81372c103b4e8c1d57733ed845110136e561d09897b4bbc3ff` |
| `OPENISP_20261228_124813_1.0x_HDR.dng` | 24,029,460 | 100 | 1.82 | `GBRG` | 0.0289 | 0.1427 | `268da861eebad77ea65b3dbfa6e3def76a5f4726f7d0c8f0f51bf16c11dccc07` |
| `OPENISP_20261228_124956_1.0x_HDR.dng` | 24,029,460 | 100 | 1.28 | `GBRG` | 0.0418 | 0.1445 | `4b41179315e4765d32341c8a5cbadc00246cebbc4e25c4ab8ac15c81d82b4f87` |
| `OPENISP_20261228_125210_1.0x_HDR.dng` | 24,029,460 | 100 | 2.84 | `GBRG` | 0.0361 | 0.5235 | `ca1de4bf5994605c048e0c8ed07f0fc9f2a63987be89bff78a4d594f7805bd2e` |

---

## 3. 后续补采建议（纯物理无 AI 干净底片）

- **推荐光线**：冬季上午 `10:00–15:30` 阴天/多云散射光（`ISO 100`，快门 `≥ 1/100s`），高光不死白、色彩中性。
- **推荐场景（每类 3–5 组，专用采集 App 连拍 8–16 帧）**：建筑墙面/窗框、树枝/枯草/树叶、织物/书页文字/桌面杂物、天空/渐变白墙与暗角。

---

## 4. 联合降噪 + 去马赛克（`JDD-HP3-v1`）真线性 RGB 数据集

- **本地路径**：`local_data/raw_datasets/jdd_gt_v1/`（`metadata.json` 同目录）
- **构成（75% Unprocessed DIV2K + 25% 真实 HP3 2×2 超像素真 RGB）**：
  1. **`hp3_superpixel/{train,val}/`**：从 `hp3_clean_gt_v1` 无插值提取 `[R, 0.5*(Gr+Gb), B]`（`(3, 1500, 2000)` float32 `.npy`），共 6 组 train + 1 组 val。
  2. **`local_data/raw_datasets/div2k/DIV2K_valid_HR/`**：100 张无损 2K PNG（`JDD-v1`: `80 train / 20 val`；`JDD-v2`: 固定 `80..99` 共 20 张作为验证集），来自 `https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip`（`449.0 MB`）。
  3. **`local_data/raw_datasets/div2k/DIV2K_train_HR/`**（`JDD-v2` 新增）：**800 张**无损 2K PNG，来自 `https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip`（`3,530.6 MB`, SHA-256 `9d0b9c463f6e35b6c62cc6a930ee2224f670b34c1df841a57670f9acf0f6c335`），经逆 sRGB EOTF → `0.5×` 抗去马赛克下采样（50% 概率）→ 实测 HP3 `ColorMatrix1` → 随机 WB（`R: 1.5–2.6, B: 1.3–2.2`）与曝光缩放 → `RGGB` 马赛克 + `HP3ELDNoiseSynthesizer` 物理噪声合成。
