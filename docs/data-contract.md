# 数据契约（Data Contract）— 模板与冻结规范

> **状态**：`DRAFT`（待 Phase 0 实机探测 & Phase 1 离线盲测后冻结为 `FROZEN`）。  
> 本文件用于统一 PC 离线管线（`research/`）与手机端 C++ 引擎（`engine/`）之间的每一个数值定义，避免“PC 正常、真机偏色/发灰/涂抹”。

---

## 1. 传感器与 RAW 采集契约（1× 静态元数据已填，待 2.1× ISZ 实拍 DNG 核验后冻结）

| 字段 | 1× 模式（Cam 0 静态元数据） | 2.1× ISZ 模式 | 备注 |
| :--- | :--- | :--- | :--- |
| 分辨率（RAW 有效区） | `4000×3000`（active `4,4,4000,3000`）；MaxRes `8000×6000`（active `16,16,8000,6000`） | `TBD` | 实测 `binningFactor = 2×2`；`maxNumOutputStreams = [1 RAW, 3 YUV, 2 STALL]` |
| 格式（RAW10 / RAW16） | `RAW10` / `RAW_SENSOR` / `RAW_PRIVATE` 均支持 | `TBD` | Phase 1 抓 DNG 时确认 stride 与实际打包 |
| CFA 排列（`RGGB`/`BGGR`/`GRBG`/`GBRG`） | **`GBRG`**（静态元数据） | `TBD` | **重要：非 `RGGB`！1× 与 2.1× 需在实拍 DNG 中二次核验** |
| 黑电平（4 通道） | `64 64 64 64`（10-bit） | `TBD` | 实拍时再核对动态黑电平 |
| 白电平 | `1023`（10-bit） | `TBD` | 静态元数据；ISO 范围 `100~12800`（`maxAnalog=12800`） |
| 镜头阴影表（LSC） | `TBD` | `TBD` | `shading.availableModes = [0, 1, 2]` |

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
