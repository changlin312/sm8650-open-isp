# P0 验证报告：Stage-1 空间有效帧数 $N_{\text{eff}}(x,y)$ + ELD 信噪比统一驱动 Stage-2 动态降噪

- **基线提交**：`ce25817` (`main`, `v1.0.0`)
- **开发分支**：`feat/iq-p0-spatial-neff-snr-blend`
- **日期**：`2026-12-25`
- **状态**：主机 18/18 单测 PASS · Android `arm64-v8a` (`libmyrawpipe.so` / `raw_pipe_cli` / `test_core_cpu`) 编译通过 · 4 组魅族 21 实拍多帧数据集离线 A/B 验证通过（待连接真机复测实拍耗电与主观观感）

---

## 1. 改动摘要

1. **Stage-1 空间有效帧数图 `SpatialNeffMap`**（[`engine/core/bayer_tiler.h`](../engine/core/bayer_tiler.h)、[`engine/core/bayer_tiler.cpp`](../engine/core/bayer_tiler.cpp)、[`engine/gpu/hdrplus_opencl.h`](../engine/gpu/hdrplus_opencl.h)、[`engine/gpu/hdrplus_opencl.cpp`](../engine/gpu/hdrplus_opencl.cpp)）：
   - 复用 Stage-1 OpenCL `wiener_merge_32x32_fast` 已输出的每 tile 4ch 有效帧数增量 `d_ch_neff_`（`[ny * nx * 4]`，4000×3000 下为 `93×124`），经 4 通道均值还原为 $N_{\text{eff}}(r,c) \in [1.0, N]$。
   - 在 CPU 端执行可分离 5-tap 高斯平滑（`[1, 4, 6, 4, 1]/16`，耗时仅 **`0.15 ms`**），消除 tile 网格跳变并保留局部运动区域 $N_{\text{eff}}$ 跌落特征；CPU 参考路径 `merge_cpu` 同步输出位对齐的 `SpatialNeffMap`。
2. **Stage-2 ELD 噪声模型与 $\text{SNR}_{\text{eff}}(x,y) \to \alpha(x,y)$ 自适应混合**（[`engine/core/bayer_tiler.cpp`](../engine/core/bayer_tiler.cpp)、[`engine/api/raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)、[`engine/cli/main.cpp`](../engine/cli/main.cpp)）：
   - 严格在乘 `G_ettr` 前的线性 `[0, 1]` 域，由已标定 ELD 噪声表（1.0× / 2.0× ISZ / 0.7× UW）计算 $K_{\text{shot}} = K_{\text{dn}} / \text{scale\_dn}$、$\sigma_{\text{read}}^2 = (\sigma_{\text{read,dn}} / \text{scale\_dn})^2$。
   - 在 `finalize_and_blend_bayer()` 4 线程循环中，使用 L1 驻留 3 行滚动缓冲计算 $3\times 3$ 引导亮度 $I(x,y)$（以 `2×2` Bayer quad 为单位，确保同 quad 4 像素共享同一 $\alpha$，零色度伪影），双线性插值采样 $N_{\text{eff}}(x,y)$，计算：
     $$\text{SNR}_{\text{eff}}(x,y) = \frac{I(x,y)}{\sqrt{(K_{\text{shot}} I(x,y) + \sigma_{\text{read}}^2) / \max(N_{\text{eff}}(x,y), 1.0)}}$$
   - 通过线程安全的 L1 驻留 1024 点查表（`log2` 尾数表 + Logistic Sigmoid 表，消除 300 万次 `log2f/expf`）将 $\log_2(\text{SNR}_{\text{eff}})$ 平滑映射至 $\alpha \in [0.12, 0.96]$（默认 $s_0 = 4.6$、斜率 $k = 1.15$），并支持通过 `shadow_lift_bias` 与 Stage-3 Auto-ETTR / 局部暗部提亮联动。
   - 完整保留 `--full-ai`（$\alpha \equiv 1.0$ 恒定直通）与 `KSigmaSafeRange` 低 ISO 高光防洋红保护门控；`raw_pipe_cli` 提供 `--legacy-luma-blend` 供 A/B 对比。

---

## 2. 单元测试与性能验证（`test_core_cpu` 18/18 PASS）

新增 `TEST 18` 覆盖全部 P0 验收项：

| 验收项 | 实测结果 | 目标要求 | 状态 |
| :--- | :--- | :--- | :--- |
| $N_{\text{eff}}(x,y)$ 范围与平滑性（step=5.8 阶跃） | 严格在 `[1.0, 8.0]`，最大相邻 tile 阶跃 `5.8 → 2.175` | 严格 $\in [1.0, N]$ 且平滑无块状跳变 | PASS |
| Stage-1 静/动分离（左静右动 4 帧合成） | `left = 3.83` vs `right = 2.10` | 运动区域 $N_{\text{eff}}$ 显著低于静止区域 | PASS |
| $\text{SNR}_{\text{eff}} \to \alpha$ 严格单调性 | 亮度递增 / $N_{\text{eff}}$ 递增均严格单调递减 | 严格单调 | PASS |
| 4 象限参考区间（HP3 1.0× @ ISO 1600） | 亮静 **`0.193`** / 亮动 **`0.355`** / 暗静 **`0.578`** / 暗动 **`0.898`** | `0.10–0.25` / `0.25–0.45` / `0.45–0.70` / `0.85–1.00` | PASS |
| Stage-3 暗部提亮偏置联动（`bias=0.8`） | 暗静 `0.578 → 0.634`（`+0.056`） | 提亮偏置越大，$\alpha$ 单调上调 | PASS |
| 4 线程 vs 单线程接缝一致性 | `max_abs_diff = 0.00e+00` | 零线程带接缝 | PASS |
| 12MP (`4000×3000`) 增量耗时（主机 x64） | 平滑 `0.15 ms` + 混合 `9.5 ms → 26.0 ms`，净增量 **`+16.6 ms`** | **`< 50 ms`** | PASS |

---

## 3. 实拍 4 场景离线量化 A/B 对比（Baseline `ce25817` vs P0）

基于魅族 21 实拍 8 帧 RAW 数据集（`local_data/raw_datasets/`）及对应 Stage-1 物理融合 / Stage-2 NPU 全量降噪 DNG（中心 `1024×1024` 对齐裁剪，复用真实 Stage-1 `SpatialNeffMap` 与对应镜头 ELD 噪声表）：

| 场景 | ISO | 实测 $N_{\text{eff}}$（均值 `[min..max]`） | 亮部均值 $\alpha$（旧 → P0） | 暗部均值 $\alpha$（旧 → P0） | 低 $N_{\text{eff}}$ 区 $\alpha$（旧 → P0） | 亮部高频保留（旧 → P0） | 暗部高频保留（旧 → P0） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `night_1x` | 1497 | `6.27` `[4.52..6.64]` | `0.396 → 0.218` | `0.847 → 0.510` | `0.759 → 0.409` | `0.990 → 0.992` | `0.904 → 0.936` |
| `indoor_1x` | 1563 | `6.14` `[4.43..6.63]` | `0.528 → 0.243` | `0.847 → 0.523` | `0.734 → 0.384` | `0.988 → 0.991` | `0.897 → 0.931` |
| `backlit_1x` | 1519 | `6.39` `[4.95..6.64]` | `0.291 → 0.212` | `0.847 → 0.520` | `0.812 → 0.525` | `0.990 → 0.993` | `0.856 → 0.903` |
| `isz_2.1x` | 1881 | `6.10` `[4.43..6.50]` | `0.504 → 0.376` | `0.848 → 0.725` | `0.650 → 0.503` | `0.977 → 0.976` | `0.860 → 0.882` |

### 量化结论
1. **消除静止多帧暗部“过度涂抹”**：在 `night_1x` / `indoor_1x` / `backlit_1x` 等 8 帧静态手持场景（$N_{\text{eff}} \approx 6.1\text{–}6.4$），旧策略无视多帧降噪增益，对所有暗部一刀切施加 `α=0.847`；P0 按物理信噪比自动回落至 `α=0.510–0.523`，暗部真实纹理保留率提升 **`+3.2% ~ +4.7%`**，同时亮部维持 `α=0.212–0.243`。
2. **多传感器噪声自动适配（零人工硬编码）**：`isz_2.1x`（非像素合并，单像素噪声显著高于 `1.0x`）在 P0 下自动由 `hp3_eld_noise_profile_2.0x.json` 感知更低 $\text{SNR}_{\text{eff}}$，暗部 $\alpha$ 自动上浮至 **`0.725`**（vs `1.0x` 的 `0.510`），亮部上浮至 **`0.376`**（vs `1.0x` 的 `0.218`），天然适配 `1.0x` / `2.0x ISZ` / `0.7x UW` 三套传感器噪声特性。
3. **动态物体抗噪兜底**：当画面存在局部运动导致 $N_{\text{eff}} \to 1.2$ 时，暗动区自动拉高至 `α ≈ 0.90`，亮动区上浮至 `α ≈ 0.36`，无需重训 NPU 权重即可在零鬼影前提下抑制单帧残留噪点。

---

## 4. 构建与真机状态

- **Android `arm64-v8a` 交叉编译**：`powershell -ExecutionPolicy Bypass -File engine\build_android.ps1` **PASS**（生成 `libmyrawpipe.so`、`raw_pipe_cli`、`test_core_cpu`，零编译警告）。
- **真机状态**：当前执行环境 `adb devices` 未检测到已连接的魅族 21，待连接后可使用 `app/openisp/build_and_install.ps1` 与 `raw_pipe_cli` 补充真机端到端耗时日志与夜景/运动实拍样张复验。
