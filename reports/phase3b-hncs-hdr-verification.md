# Phase 3B 门禁验证报告 — HNCS 自然影调 + 动态 CCM + Stage 3A 数字底片 + ISO 21496-1 Gain Map HDR

> **分支**：`feat/phase3b-hncs-hdr-gainmap`（基于 `main` `v0.6.0-phase3a`，收口合入 `main` tag **`v0.7.0-phase3b`**）  
> **App 版本**：`com.sm8650.openisp` `v0.2.0-phase3b`（`versionCode=2`）  
> **真机**：魅族 21（`M2461` / SM8650 `pineapple`, ADB `461QYFDQ2247V`），ColorOS 17 `/system` + 魅族原厂 `/vendor`（Android 16）  
> **验证结论**：**PASS**（CCM 链路核验、Stage 3A/3B 解耦、C1 S 曲线与暗部厚度微调、`5100K`/`2700K` 台灯实拍及字节级 ISO 21496-1 / MPF / Display P3 ICC 校验全部通过，用户目视满意）

---

## 1. 核心架构与交付

### 1.1 Stage 3A / Stage 3B 严格解耦
- **Stage 3A（纯客观数字底片）**：新增 `develop_linear_display_p3_f32()`（[`engine/develop/hdr_iso21496.h`](../engine/develop/hdr_iso21496.h)），输出未旋转、零曲线/零饱和度偏置的线性 Display P3 `float32` 底片（供 Phase 3C SpectraLab 胶片模拟直接消费）。
- **Stage 3B（`STANDARD` 参考显影）**：`develop_stage3_hncs_hdr()`（[`engine/develop/hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp)）：
  - 未截断双线性 LSC（保留边角 `> 1.0` 高光裕量）→ Malvar-He-Cutler 5×5 精确绿相位去马赛克
  - 高光保留白平衡 + 绿通道临近饱和（`0.92–0.995`）平滑防洋红钳位
  - **三级 CCM 优先级链路**：
    1. `DYNAMIC_CCT`（`mode=1`）：Camera2 动态 `CaptureResult.COLOR_CORRECTION_TRANSFORM`（`burst_cct` → `preview_cct` 回退）左乘精确 `M_sRGB_to_DisplayP3`（保留 Display P3 广色域）
    2. `DNG_CM1_CM2_BRADFORD`（`mode=2`）：DNG Ch.6 `CM1↔CM2` 逆色温插值 + Bradford 色适应 + 右乘 `diag(ASN)`，仅单标量缩放（彻底去除旧版裸 `inv(CM1)` 逐行归一化退化）
    3. `IDENTITY`（`mode=0`）：回退 `M_sRGB_to_DisplayP3`
  - **HNCS 参考影调与自然色彩（收口定版）**：
    - `exposure_scale = 1.18`（较中间版 `1.35` 回落约 `-0.19 EV`，为 HDR 保留更充裕高光空间）
    - C1 连续温和 S 曲线：`x_ref=0.22, gamma_s=1.20`，在 `k=0.50` 处斜率精确连续衔接柔和肩部滚降
    - 70% 保亮度 + 30% 分通道胶片反差混合（中性灰严格 `0` 色偏）
    - 自然饱和度 `+14%` + 低饱和自适应 vibrance `+14%`（含肤色防偏橙保护、有机植被绿微分离、高光轻柔去饱和）
    - 半分辨率 ISO 21496-1 Gain Map：`k_hdr=0.62` 以下恒为 `0`（零假 HDR 提亮暗部/中灰），`32×32` 分块缓存友好旋转输出

### 1.2 Android 端集成与 UI 修复
- `Camera2Controller`：缓存 `SENSOR_COLOR_TRANSFORM2`，逐帧抓取 `burst_cct` / `preview_cct` 并记录 `OPENISP_COLOR_META`。
- `CaptureQueue`：`Display P3` `Bitmap` + `android.graphics.Gainmap`（跳过 Ultra HDR JPEG 的 `ExifInterface.saveAttributes()` 保护 MPF 偏移），写入后自动回读校验 `hasGainmap()` 与 `ratioMax`。
- `MainActivity`：`WindowInsets.Type.systemBars()` 修复 `targetSdkVersion=35` 顶部 HUD 与状态栏重叠，新增 **`HDR:1.8 / 2.0 / 1.5 / SDR:0.0`** 切换按钮。

---

## 2. 真机 `BURST_CCT` 链路核验（魅族 21 实测）

```text
OPENISP_COLOR_META src=BURST_CCT asn=[0.5400,1.0000,0.5576] awb=[1.851,1.000,1.000,1.794]
  burst_cct   = [1.383, -0.367, -0.023; -0.180, 1.109, 0.078; 0.023, -0.805, 1.781]
  preview_cct = [1.383, -0.367, -0.023; -0.180, 1.109, 0.078; 0.023, -0.805, 1.781]
BURST_DONE 4000x3000(8f) n_eff=6.573 ccm=DYNAMIC_CCT
  p3_row0 = [1.115, -0.109, -0.006]  p3_diag = [1.115, 1.052, 1.627]
  alloc=0.0 up=2.9 align=415.1 wiener=654.1 dl=43.7 s2=175.5(npu=83.8) s3=253.8 total=1575.4 ms
```

- 确认真实走通动态 `COLOR_CORRECTION_TRANSFORM`（`ccm=DYNAMIC_CCT`），未静默回退至弱 `CM1/CM2`。
- 诊断确认此前发灰根因为：（a）旧版 `inv(CM1)` 逐行归一化产生正非对角项退化；（b）旧版 `1.04 * x` 纯直线与 `+4%` vibrance 过弱。

---

## 3. 主机单元测试（`engine/tests/test_core_cpu.cpp`, 零警告全通过）

- `[TEST 1–8]` 全部回归通过（文件 / 内存模板 DNG 往返 `max_abs_diff = 0.000000e+00`，Stage 3 中灰 `max_chroma = 0`）
- `[TEST 9]` HNCS HDR（`64×64`, 90° 旋转，`exposure_scale=1.18`）：`gm=32x32 ccmMode=2 ratioMax=2.085 headroom=1.06EV midRGB=(123,123,123) midChroma=0 gmMid=0 gmSpec=247`
- `[TEST 9b]` DNG `CM1+CM2` Bradford：`mode=2 midRGB=(123,123,123) midChroma=0`
- `[TEST 9a]` `DYNAMIC_CCT`：`mode=1 midChroma=0 redId=(209,150,148,d=59) redCct=(231,134,153,d=97)`（较最初 `d=47` 色度分离提升 **`+106%`**）
- `[TEST 9c]` Stage 3A 纯线性 Display P3 底片：`mode=1 mid=(0.18000,0.18000,0.18000) max_diff=5.96e-08`

---

## 4. 真机端到端耗时与 `5100K` / `2700K` 实拍验收

### 4.1 端到端算力耗时（8 帧 `4000×3000 GBRG`，Display P3 HDR JPG + 16-bit DNG）

| 拍摄 | 模式 | `cl_alloc` | `s2_wall` (`npu`) | `s3_dev` | **`engine_total`** | `verified_gm` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 初版冷态 | `1.0×`（ISO 1378） | `548.5` | `202.5` (`88.9`) | `280.6` | `2154.9 ms` | `true` (`1.262`) |
| 初版稳态 | `1.0×`（ISO 1378） | `0.0` | `172.4` (`85.6`) | `280.2` | `1574.4 ms` | `true` (`1.292`) |
| 动态 CCM 稳态 | `1.0×`（ISO 12800） | `0.0` | `175.5` (`83.8`) | `253.8` | **`1575.4 ms`** | `true` (`1.371`) |

### 4.2 定版（`exposure_scale=1.18, gamma_s=1.20`）台灯双色温实拍字节级校验

| 场景 / 文件 | 尺寸 / 大小 | RGB 均值 | `p1 / p10 / p50 / p90 / p99` | `ICC` | `ISO 21496-1` / `XMP` | `MPF GainMap`（`1500×2000 L`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2700K` 暖光（`160634`） | `3000×4000` (`3.54 MB`) | `(137.4, 107.4, 72.8)` | `3 / 37 / 102 / 180 / 228` | Display P3 | `True` / `True` | OK (`77,003 B`, `p95=0`, `p99=5`, `max=255`, `0%=97.7%`) |
| `5100K` 白光（`160651`） | `3000×4000` (`3.16 MB`) | `(125.8, 119.0, 93.4)` | `4 / 46 / 112 / 187 / 225` | Display P3 | `True` / `True` | OK (`82,719 B`, `p95=0`, `p99=23`, `max=255`, `0%=96.5%`) |

- **对比调优前（`1.35, 1.16`）**：`5100K` 下 `p10: 60 → 46`、`p50: 122 → 112`；`2700K` 下 `p10: 52 → 37`、`p50: 113 → 102`，暗部与中灰明显更扎实厚实，高光 `p99=225–228` 过渡自然，用户实拍确认满意。
- **ICC 描述**：`Display P3 Gamut with sRGB Transfer`（`520 B`）。
- **Gain Map 纯净度**：`96.5%–97.7%` 暗部与中灰严格为 `0`，仅在真实高光处生效。

---

## 5. 后续方向（Phase 3C）

- 基于已解耦的 **Stage 3A 纯线性 Display P3 底片** `develop_linear_display_p3_f32()` 与 **16-bit 线性 DNG**，在 `third_party/` 登记并接入开源仓库 **SpectraLab**（Halation / Bloom / 3D `.cube` LUT / 颗粒 / 暗角）实现 `FILM` 胶片模拟模式。
- 可选增强：户外高反差逆光/夜景盲评；无损保留 Ultra HDR JPEG EXIF（需同步更新 MPF 偏移）。
