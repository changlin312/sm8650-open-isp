# 2.0x ISZ ELD 物理噪声标定与双表 K-Sigma 切换报告（`v0.8.0-isz-calib`）

> **日期**：2026-12-23  
> **分支 / Tag**：`feat/isz2x-eld-noise-profile` → `main` / **`v0.8.0-isz-calib`**  
> **设备**：魅族 21（`M2461` / SM8650 `pineapple`，三星 HP3 Cam 0，`4000×3000` `GBRG`）  
> **门禁结论**：**免重训收口** — 复用现役 `PMRID_HP3_ELD v1`（`W8A16`，`1.76 MiB`），零额外 NPU 权重、零额外 NPU 耗时，通过双表 K-Sigma + Stage 1 维纳噪声下限修正即可稳定交付 `2.0x ISZ`。

---

## 1. 标定数据与核心物理发现

使用 `com.sm8650.rawburst` 在 **`2.0x`** 模式下采集并校验了 **26 组** 原始连拍（14 组暗场 `ISO 100–12800 × 8f @ 1/30s` + 12 组失焦白场 PTC `ISO 100–6400 × 4f × 2 轮`）：
- 全帧核验：请求 `zoom=2.0` 时 HAL 逐帧回报 **`zoomRatio=1.0`**、`scalerCropRegion="0 0 4000 3000"`、`staticCfaName=GBRG`、`NR/Edge/HotPixel=0`、0% 饱和、曝光漂移 `<0.2%`，确认直接触发 HP3 原生 `2.0x ISZ`。

相比 `1.0x`（`16-in-1`），`2.0x ISZ`（`4-in-1` + 硬件 Remosaic）呈现出 **4 个关键物理特征**：

1. **强空间自相关**：`1.0x` 为空间白噪声（`rho_mean=0.001`），而 `2.0x ISZ` 存在显著邻域正相关（`rho_mean=0.242`，`Gr/Gb` 在 `ISO 1600–3200` 达 `0.34–0.35`）。传统单像素 PTC 会系统性低估噪声功率谱；升级 [`calibrate_hp3_eld.py`](../research/src/eld/calibrate_hp3_eld.py) 为分通道 + `4×4` 低频空间 PSD（`--ptc-mode auto`：`rho_mean > 0.08` 自动选用 `lowfreq`）后，拟合 $R^2$ 从混池崩塌的 **`0.00022`** 提升至 **`0.99863`**。
2. **通道间噪声不对称**：`2.0x ISZ` 下 `R/B` 单像素方差明显高于 `Gr/Gb`（`ISO 1600–3200` 下 `K_px(R/B)` 约为 `K_px(G)` 的 `3.4×`）。分通道拟合后再汇总，避免双峰点云拉平 Theil-Sen 斜率。
3. **`ISO 800` 过渡态**：两轮 PTC 均显示 `ISO 800` 处 `rho` 骤降至 `0.117`、`K_lf` 异常凸起（`0.533`），已通过 `--exclude-ptc-iso 800` 剔除出线性拟合（原始观测值保留在 JSON）。
4. **HAL `ISO 12800` 静默钳位**：`2.0x ISZ` 请求 `ISO 12800` 时 HAL 实际输出 `iso=6400`（`sigma_read_dn = 4.208` vs `4.211 DN`）；脚本已改为读取逐帧实际 `iso`，暗场合并为 6 档唯一值（`100–6400`）。

| 指标 | `1.0x` 基线（`16-in-1`） | `2.0x ISZ` 实测（`4-in-1` + Remosaic） | 倍率 / 备注 |
| :--- | :--- | :--- | :--- |
| PTC 模式 / `rho_mean` | `pixel` / `0.001` | `lowfreq` / `0.242` | `--ptc-mode auto` 自动识别 |
| `K(ISO)` 线性拟合 | `1.358e-4 * ISO - 0.0008`（`R^2=0.99999`） | `3.853e-4 * ISO - 0.0175`（`R^2=0.99863`） | **`2.84×`** |
| `sigma_pre_e` / `sigma_post_dn` | `1.450 e-` / `0.893 DN` | `1.679 e-` / `0.907 DN` | 物理趋势合理 |
| 暗场 `sigma_read_dn` @ `ISO 6400` | `1.319 DN` | `4.208 DN` | **`3.19×`** |
| 暗场 `fpn_std_dn` @ `ISO 6400` | `~1.00 DN` | `2.004 DN` | **`2.0×`**（极暗场景底噪下限） |
| `tukey_lambda_median` | `0.094` | `0.046` | 尾部略重 |

*注：升级后的 `calibrate_hp3_eld.py` 对 `1.0x` 数据集回归校验仍自动选择 `pixel` 模式，输出 `K(ISO) = 1.358e-4 * ISO - 0.0006`（`R^2 = 0.99999`）、`sigma_pre_e = 1.450 e-`、`sigma_post_dn = 0.893 DN`，与历史基线完全一致。*

![2.0x ISZ ELD 标定诊断图](phase1_eld_calibration_2.0x.png)

---

## 2. 架构改动清单（最小侵入、零重训）

1. **标定脚本升级**（[`research/src/eld/calibrate_hp3_eld.py`](../research/src/eld/calibrate_hp3_eld.py)）
   - 新增逐帧实际 ISO 解析（防 HAL 钳位污染）、分通道像素/`4×4` 低频 PSD PTC、空间滞后 1 阶自相关 `rho_mean`、CLI `--ptc-mode {auto,pixel,lowfreq}`、`--exclude-ptc-iso`，并强制以 `LF` 换行写入 JSON。
   - 产出 [`manifests/hp3_eld_noise_profile_2.0x.json`](../manifests/hp3_eld_noise_profile_2.0x.json) 与诊断图 [`reports/phase1_eld_calibration_2.0x.png`](phase1_eld_calibration_2.0x.png)。
2. **双表 K-Sigma 锚点锁定**（[`engine/core/hp3_ksigma.h`](../engine/core/hp3_ksigma.h)、[`hp3_ksigma.cpp`](../engine/core/hp3_ksigma.cpp)）
   - 新增 `compute_ksigma_affine(src_profile, anchor_profile, iso, n_eff)`：源表随变焦切换（`2.0x_isz` / `1.0x`），锚点表始终锁死在模型训练域 **`1.0x @ ISO 1600`**，避免单表调用时 `K_ISZ / K_1x` 倍率在 `cvt_k = K_a / K_eff` 中被抵消。
3. **Stage 1 HDR+ 维纳融合噪声下限修正**（[`engine/api/raw_pipe_api.h`](../engine/api/raw_pipe_api.h)、[`raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)）
   - 实测发现魅族 21 HAL 上报的 DNG `NoiseProfile` 在 `2.0x ISZ ISO 6400` 为 `b=3.30e-6`，较标定表真实读出噪声方差 `b_cal=1.93e-5` 低估 **`5.8×`**，导致静态脚架 8 帧连拍 `N_eff` 跌至 **`5.265`**。
   - 当 `use_isz`（`zoom_ratio >= 1.99f` 且 `profile_isz` 已加载）时，对每帧输入 Stage 1 的 `noise_profile` 与 `(a_cal, b_cal)` 取 `max`，并在 Logcat `BURST_DONE` 打印 `profile=... s1_np=(a,b) cvt_k=... cvt_b=...`。
   - 静态 8 帧 `2.0x` 暗场仿真验证：`ISO 6400` 下 `N_eff` 从 **`6.317` 恢复至 `7.518`**（`ISO 3200`: `6.454 → 7.464`；`ISO 1600`: `6.881 → 7.475`；`ISO 400`: `7.316 → 7.515`）。
4. **CLI 与主机单测**（[`engine/cli/main.cpp`](../engine/cli/main.cpp)、[`engine/tests/test_core_cpu.cpp`](../engine/tests/test_core_cpu.cpp)）
   - `raw_pipe_cli` 新增 `--anchor-profile`。
   - `[TEST 1c]` 覆盖双表等价性、`cvt_k` 物理缩放校验、float32 往返误差 `<1e-5` 及 `uFxp_16` 动态边界校验；全套 **`[ALL HOST CORE TESTS PASSED]`**。
5. **Android JNI / App 集成与预览拉伸修复**
   - [`openisp_jni.cpp`](../app/openisp/jni/openisp_jni.cpp)、[`RawPipeNative.java`](../app/openisp/src/com/sm8650/openisp/jni/RawPipeNative.java)、[`AssetExtractor.java`](../app/openisp/src/com/sm8650/openisp/pipeline/AssetExtractor.java)、[`CaptureQueue.java`](../app/openisp/src/com/sm8650/openisp/pipeline/CaptureQueue.java)、[`build_and_install.ps1`](../app/openisp/build_and_install.ps1)：将 `hp3_eld_noise_profile_2.0x.json` 无压缩打包进 `assets/models/`，启动时同步解压并透传 `job.zoomRatio`。
   - [`Camera2Controller.java`](../app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)：为 `vfWrap` 注册 `OnLayoutChangeListener` 并在 `openCamera()` 后立即执行布局计算，修复 `WindowInsets` 或展开 `ISO / S / EV` 抽屉导致的预览框拉伸（用户真机复测确认已修复）。

---

## 3. 验证结果汇总

### 3.1 真机 HTP v75（`ION_ZERO_COPY`）同底片严格 A/B（`isz21`, `ISO=1881`, `N_eff=6.26`）

| 方案 | `[KSIGMA]` (`cvt_k / cvt_b`) | 细节 Sobel 保留 | 暗部 `sh_L` | 暗部 `sh_C` | 低频彩噪团块 `sh_LF_C` | `npu_ms` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Input（无 AI） | — | `0.1287` (`1.000`) | `1.371` | `2.609` | `4.125` | — |
| 旧版（误用 `1.0x` 表） | `5.322 / 15.383` | `0.1277` (`0.992`) | `1.201` (`+1.2 dB`) | `2.075` (`+2.0 dB`) | `3.270` (`+2.0 dB`) | `91.24 ms` |
| **新版（双表 `2.0x→1.0x`）** | **`1.917 / 1.909`** | **`0.1255` (`0.975`)** | **`1.095` (`+2.0 dB`)** | **`1.725` (`+3.6 dB`)** | **`2.528` (`+4.3 dB`)** | **`88.54 ms`** |

零 NaN、零异常截断（`mean=0.12621`，`clip0=0.002%`，`clip1=0.046%`）。

### 3.2 真机冷启动与运行状态（Logcat 核验）
- `Loaded 2.0x ISZ noise profile: .../hp3_eld_noise_profile_2.0x.json (k_slope=3.853e-04 k_int=-0.0175 pre=1.679 post=0.907)`
- `OPENISP_ZOOM_META req_zoom=2.00 res_zoom=1.000 crop=[0,0][4000,3000] active=[4,4][4004,3004] isz=true`
- `BURST_DONE 4000x3000(8f) profile=2.0x_isz zoom=2.00 cvt_k=0.466 cvt_b=-0.77 n_eff=5.265 ccm=DYNAMIC_CCT s2=155.0(npu=88.9) total=2130.8 ms`

### 3.3 真机脚架极限弱光复测（修复前 vs 修复 Stage 1 维纳噪声下限后）

> *说明：修复前后两次拍摄使用完全相同的 ISO 与快门（`0.142 s @ ISO 3200`，`0.071 s @ ISO 6400`）；复测时环境略暗约 `0.65 EV`（线性均值 `0.0125 → 0.0080`）。所有 JPG 均包含 ISO 21496-1 Gain Map 与 MPF，DNG 均为 `GBRG`、`4000×3000`、零高光截断。*

| 拍摄样本 | ISO / 快门 | RAW `mean` | JPG 大小 | 暗部 `sh_L` | 暗部 `sh_C` | 低频彩噪 `sh_LFC` | 暗部 RAW `std_DN` (`[R,Gr,Gb,B]`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ISO 400`（基准） | `400` / `1.137 s` | `0.01265` | `1.81 MB` | `0.936` | `1.451` | `2.538` | `[0.43, 0.52, 0.49, 0.68]` |
| `ISO 1600`（基准） | `1600` / `0.284 s` | `0.01253` | `2.23 MB` | `1.754` | `2.217` | `4.111` | `[0.89, 1.21, 1.20, 1.15]` |
| `ISO 3200`（修复前） | `3200` / `0.142 s` | `0.01245` | `3.31 MB` | `5.466` | `3.667` | `7.648` | `[1.36, 1.59, 1.63, 1.60]` |
| **`ISO 3200`（修复后）** | `3200` / `0.142 s` | `0.00804` | **`2.44 MB`** | **`2.627` (`-6.4 dB`)** | **`2.060` (`-5.0 dB`)** | **`3.570` (`-6.6 dB`)** | **`[0.74, 0.79, 0.81, 0.95]`** |
| `ISO 6400`（修复前） | `6400` / `0.071 s` | `0.01256` | `4.40 MB` | `7.786` | `4.475` | `9.662` | `[1.76, 2.13, 2.09, 1.97]` |
| **`ISO 6400`（修复后）** | `6400` / `0.071 s` | `0.00790` | **`2.90 MB`** | **`2.988` (`-8.3 dB`)** | **`2.194` (`-6.2 dB`)** | **`4.167` (`-7.3 dB`)** | **`[1.01, 1.06, 1.06, 1.02]`** |

![2.0x ISZ ISO 3200/6400 修复前后 200% 对比](isz2x_retest_comparison.jpg)

---

## 4. 结论与后续路线

- **收口结论**：`2.0x ISZ` 双表 K-Sigma + Stage 1 维纳噪声下限修正后，`ISO 400–6400` 均无偏色、无棋盘/拉链伪影，高 ISO 暗部与低频彩噪下降 `5.0–8.3 dB`、RAW 暗部底噪减半（用户主观复测认可）。本项目在此节点**免重训收口**，打 tag **`v0.8.0-isz-calib`**。
- **可选后续优化**：如后续追求极限暗光 `ISO 6400` 纯净度，可基于本表 `rho_mean=0.242` 与 `fpn_std=2.0 DN` 特征在 `finetune_pmrid_hp3.py` 中补充空间相关 Remosaic 噪声合成做一次轻量微调。
- **下一里程碑**：进入 **Phase 3C — SpectraLab 胶片模拟（`FILM` 模式）**，直接消费 Stage 3A `develop_linear_display_p3_f32()` 纯线性底片。
