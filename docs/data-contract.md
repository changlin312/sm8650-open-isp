# 数据契约（Data Contract）— 模板与冻结规范

> **状态**：`DRAFT`（待 Phase 0 实机探测 & Phase 1 离线盲测后冻结为 `FROZEN`）。  
> 本文件用于统一 PC 离线管线（`research/`）与手机端 C++ 引擎（`engine/`）之间的每一个数值定义，避免“PC 正常、真机偏色/发灰/涂抹”。

---

## 1. 传感器与 RAW 采集契约（待 Phase 0 实测填充）

| 字段 | 1× 模式 | 2.1× ISZ 模式 | 备注 |
| :--- | :--- | :--- | :--- |
| 分辨率（RAW 有效区） | `TBD` | `TBD` | 核对 active array / crop region |
| 格式（RAW10 / RAW16） | `TBD` | `TBD` | 确认打包方式与 stride |
| CFA 排列（`RGGB`/`BGGR`/`GRBG`/`GBRG`） | `TBD` | `TBD` | **重点校验 1× 与 2.1× 是否一致** |
| 黑电平（4 通道） | `TBD` | `TBD` | 来自 DNG tag / Camera2 dynamic black level |
| 白电平 | `TBD` | `TBD` | 如 1023 / 4095 / 16383 |
| 镜头阴影表（LSC） | `TBD` | `TBD` | 是否启用及获取来源 |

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
