# 数据契约（Data Contract）— 模板与冻结规范

> **状态**：`DRAFT`（待 Phase 0 实机探测 & Phase 1 离线盲测后冻结为 `FROZEN`）。  
> 本文件用于统一 PC 离线管线（`research/`）与手机端 C++ 引擎（`engine/`）之间的每一个数值定义，避免“PC 正常、真机偏色/发灰/涂抹”。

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
| 镜头阴影表（LSC） | `17×13` + DNG `OpcodeList2`（3,908 B GainMap） | `17×13` + DNG `OpcodeList2`（3,908 B GainMap） | 离线管线需明确是否应用 `OpcodeList2` |
| HAL 处理关闭验证 | `NR=0, EDGE=0, HOT_PIXEL=0` | `NR=0, EDGE=0, HOT_PIXEL=0` | 曝光漂移 `0.07%`（1×）/ `0.01%`（2.1×），完全锁死 |

---

## 2. 预处理与模型输入/输出契约（待 Phase 1 选型后填充）

- **选定主力模型**：`TBD`（PMRID / DemosaicNet / RawNIND-JDDC）
- **通道排布**：`TBD`（例如 4 通道 Bayer `H/2 × W/2 × 4` `[R, Gr, Gb, B]`）
- **黑电平扣除时机**：`TBD`（Stage 1 前 / Stage 2 前）
- **归一化区间**：`TBD`（例如 `[0, 1]` 线性域）
- **白平衡增益预乘**：`TBD`（是 / 否）
- **多帧融合后噪声参数折算**：
  - 理论缩放：$σ_{\text{merged}} \approx σ_{\text{single}} / \sqrt{N_{\text{eff}}}$
  - 实际标定系数 / 可调范围：`TBD`
- **量化精度**：`W8A16` 或 `FP16`（**严禁 RAW 激活值全 INT8**）

---

## 3. Overlap-Tile 分块与羽化契约

- **Tile 尺寸**：`TBD`（初步目标 `512 × 512`）
- **重叠边界（Overlap）**：`TBD`（初步目标 `32 px`）
- **坐标对齐规则**：Bayer 域下所有 tile 左上角 `(x, y)` **必须为 2 的倍数**（偶数对齐）
- **边界填充策略**：`reflect` / `replicate`（避免边缘黑框）
- **羽化权重窗**：`TBD`（汉宁窗 / 线性斜坡）

---

## 4. 残差混合与 DNG 交付契约

- **残差混合公式**：`Final = (1 - α) * GPU_Merged + α * NPU_Denoised`
- **默认 `α` 策略**：`TBD`（全局或亮度自适应：暗部如 `0.85`、亮部如 `0.15~0.25`）
- **输出格式**：16-bit Bayer DNG（路线 A）或 16-bit Linear RGB DNG（路线 B） + 极简预览 JPG
- **必须写入的 DNG 元数据**：`BlackLevel`、`WhiteLevel`、`CFAPattern`、`AsShotNeutral`、`ColorMatrix1/2`、`ForwardMatrix1/2`、`NoiseProfile`、`OpcodeList`（如适用）
