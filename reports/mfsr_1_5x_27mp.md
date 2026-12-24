# 1.5× (27MP, `6000×4500`) 手持亚像素多帧超分模式验证报告

> **日期**：2026-12-24  
> **分支**：`feat/mfsr-1.5x-27mp` → `main`  
> **设备**：魅族 21（SM8650 `pineapple`, Adreno 750 OpenCL + Hexagon HTP v75）  
> **门禁结论**：**PASS（已设为 App 日常默认 `27M` 模式，并保留 `27M / 12M` 一键切换）**

---

## 1. 架构设计与核心优势（Base + SNR 门控多帧高频注入）

在真机 12MP (`4000×3000 × 8 帧`) 物理 RAW 上实现非生成式 **1.5× (27MP, `6000×4500`)** 超分重建，采用 **Base + SNR-Gated Laplacian Replacement** 双频段融合架构：

1. **低频与暗部底片（100% 保留 Stage 2 `PMRID` 降噪优势）**：
   - Stage 1（Adreno 750 OpenCL 亚像素傅里叶 HDR+）+ Stage 2（HTP v75 `PMRID_HP3_ELD_v1` / `ISZ_v1`）保持原生 `1.0×` 执行，NPU 零重训、零额外耗时（`~89 ms`）。
   - Stage 3（`engine/develop/hdr_iso21496.cpp`）以 **5 线程流式条带（`96` 行/块）** 执行 `RCD + Highlight-Preserving WB + Defringe` 后，使用 **Catmull-Rom Bicubic** 升采样至 `6000×4500`。
2. **高频多帧超分细节（突破 12MP Nyquist 极限，零彩噪零鬼影）**：
   - 在 Adreno 750 OpenCL（`engine/gpu/hdrplus_kernels.cl.h`）直接复用 GPU 内已有的 `N` 帧 `4ch` 图像与亚像素对齐偏移，执行 **`mfsr_splat_1_5x`**（Wronski 结构张量各向异性核 + 噪声标定鲁棒去鬼影权重）与 **`mfsr_detail_gate_1_5x`**（5×5 高斯高频分离 + 理论多帧噪底 SNR 门控），仅回传 `int16` 亮度高通细节（`54 MB`）与 `uint8` 门控权重（`27 MB`）。
   - Stage 3 执行 **SNR 门控拉普拉斯高频替换**（$\Delta_Y = \text{clamp}(\text{gate}\cdot(\text{detail}_{\text{mfsr}} - \text{detail}_{\text{base}}))$），随后进入 Display P3 CCM、Edge-Aware 阴影提亮与 2.3 EV 物理 Ultra HDR Gain Map（`3000×2250`）。

---

## 2. PC 端真实 8 帧手持连拍定量盲测

对比 `1.5× Catmull-Rom/Bicubic` 基线与 `1.5× Base + SNR-Gated MFSR Detail`：

| 场景 | 门控放行均值 (`gate`) | 解析力 `lap_hf` 增益 | 色度伪彩 `chroma_hf` 变化 |
| :--- | :---: | :---: | :---: |
| `night` (`1.0×`) | `0.162` | **`+10.8%`** | `-0.1%`（几乎零新增彩噪） |
| `indoor` (`1.0×`) | `0.166` | **`+12.4%`** | `-0.1%`（几乎零新增彩噪） |
| `backlit` (`1.0×`) | `0.117` | **`+11.4%`** | `0.0%`（零劣化） |
| `isz21` (`2.1×`) | `0.046` | **`+2.1%`** | `+0.0%`（零劣化） |

> 平坦天空/暗部区域 `gate ≈ 0`，完整保留 Stage 2 `PMRID` 的纯净度；有效边缘/纹理区域精准放行亚像素重建高频细节。

---

## 3. 真机单测与端到端全栈验收（魅族 21）

- **SM8650 ARM64 核心单测（`test_core_cpu`，17/17 PASS）**：
  - `[TEST 17] Stage 3 1.5x MFSR (rot=90): out=360x480 gm=180x240 flat_seam=0 tex_grad=728.0 flat_grad=0.0`
- **魅族 21 APK 端到端实拍（`8 帧`, `1.0×`, `HDR:2.3`）**：
  - **`27M`（默认 `mfsr15=1`）**：
    - 输出：`4500×6000` Display P3 Ultra HDR JPEG + `2250×3000` ISO 21496-1 Gain Map（`verified_gm=true`）
    - 算力耗时：`mfsr15=672.7 ms`, `s2=181.5 ms (npu=88.9 ms)`, `s3=1547.5 ms`, **`engine_total=3544.4 ms`**, `jpg_encode=587.5 ms`（后台异步队列处理，取景器零卡顿）。
  - **`12M`（切换 `mfsr15=0`）**：
    - 输出：`4000×3000` + `2000×1500` Gain Map，`engine_total=1886.8 ms`，与改前完全一致无回归。
