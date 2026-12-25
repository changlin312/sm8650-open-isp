# P2 验证报告：Stage-3 软肩 / 夜景反差保护、27M Ultra HDR JPEG 体积 A/B 与默认相机适配

- **前序分支**：`feat/iq-p1-dpc-ettr-uw`（`cd86a95`）
- **开发分支**：`feat/iq-p2-stage3-jpeg-defaultcam`
- **日期**：`2026-12-25`
- **状态**：主机 20/20 单测 PASS · 魅族 21 真机安装运行 PASS · ColorOS 17 Ultra HDR GainMap 全挡位校验 PASS

---

## 1. Stage-3 软肩与高 ISO 夜景反差保护

1. **高光软肩微调（保持 `2.3 EV` 总 headroom 不变）**（[`engine/develop/hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp)）：
   - SDR C1 有理软肩起始拐点由 `k = 0.50` 微调至 **`k = 0.46`**（`head = 0.54`），中灰与暗部（`x <= 0.46`）完全不变，高光云层/镜面过渡更柔和；`TEST 15` 高光分层从 `6 → 7`（0 EV）与 `10 → 11`（Auto-ETTR）。
   - HDR 扩展曲线起始拐点由 `k_hdr = 0.62`、斜率 `1.35` 微调至 **`k_hdr = 0.58`**、斜率 **`1.22`**，保持 `max_hdr = exp2(2.3) ≈ 4.925×`（`2.3 EV`）上限不变，OLED 高光过渡更自然。
2. **高 ISO 夜景局部暗部提亮收敛**（[`hdr_iso21496.h`](../engine/develop/hdr_iso21496.h)、[`hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp)、[`raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)）：
   - 在 `HdrDevelopParams` 中透传真实 `iso`，当 `iso > 800` 时对 `local_shadow_lift` 施加平滑衰减 `lerp(1.0, 0.45, smoothstep(800, 3200, iso))`。
   - `TEST 20` 实测同一高动态范围场景下，`ISO 100` 暗部亮度 `34`、中灰 `126`；`ISO 3200` 暗部收敛至 **`29`**（防止夜景死黑区域过度提亮发灰），中灰保持 `124` 稳定。

---

## 2. `27M (6000×4500)` Ultra HDR JPEG `Q88 / Q90 / Q92 / Q95` 魅族 21 真机 A/B 实测

在魅族 21（ColorOS 17，Adreno 750 + Hexagon HTP v75 `ION_ZERO_COPY`）固定机位连续实拍 `6000×4500` + `3000×2250` ISO 21496-1 Gain Map（`1.0×` 8 帧，ISO ~4000）：

| JPEG Quality | 文件体积 | 较 Q95 节省 | 编码耗时 (`jpg_ms`) | Stage-2 耗时 (`s2_wall`) | ColorOS 17 GainMap 解码校验 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Q95**（旧默认） | `5,045,119 B` (**4.81 MB**) | 基线 | `613.5 ms` | `180.6 ms` (`npu=87.0 ms`) | `verified_gm=true` (`rmax=1.250`) |
| **Q92**（**新默认**） | `3,667,309 B` (**3.50 MB**) | **`-27.3%`** | `677.5 ms`（冷启） | `236.5 ms`（冷启） | `verified_gm=true` (`rmax=1.250`) |
| **Q90** | `3,157,979 B` (**3.01 MB**) | **`-37.4%`** | `597.1 ms` | `181.2 ms` (`npu=90.7 ms`) | `verified_gm=true` (`rmax=1.250`) |
| **Q88** | `2,736,403 B` (**2.61 MB**) | **`-45.8%`** | `558.0 ms` | `172.5 ms` (`npu=91.8 ms`) | `verified_gm=true` (`rmax=1.250`) |

### 结论与默认选型
- 全挡位（`Q88 / Q90 / Q92 / Q95`）均通过 Android 14+ / ColorOS 17 `BitmapFactory` 原生 `hasGainmap() == true` 与 `ratioMax` 一致性校验。
- 默认切换至 **`JPEG Q=92`**（[`CaptureQueue.java`](../app/openisp/src/com/sm8650/openisp/pipeline/CaptureQueue.java)）：在保证 `27M` 细节与高光渐变肉眼无损的前提下，直接节省 **`27.3%`** 存储空间（高纹理日光场景预计可从 ~14 MB 降至 ~10 MB）。

---

## 3. `12M` 模式“内部 1.5× MFSR 超采 + 降采样输出 12M”可行性评估

| 维度 | 现行 `12M` 路径（Stage-1 Q4 亚像素傅里叶 MFSR + RCD） | 内部 1.5× MFSR 超采 + 降采样回 `12M` |
| :--- | :--- | :--- |
| 额外耗时 | `0 ms`（已集成在 Stage-1 频域融合内） | `+725 ms`（OpenCL splat/detail）+ `~350 ms`（27M 显影与降采样）≈ **`+1.07 s`** |
| 峰值内存 | `48 MB` RGBA + `3 MB` GainMap | `108 MB` RGBA + `7 MB` GainMap + `81 MB` MFSR 缓冲（`+145 MB`） |
| 细节收益 | 已有亚像素相位对齐收益（`TEST 16: +0.13 dB`） | 降采样回 12M 后 Nyq 之上高频被抗混叠滤除，仅边缘锯齿微幅改善 |

**工程结论**：**不建议**在 `12M` 模式下强行开启内部 27M 超采再降采样。`12M` 模式定位为快速、低内存、高画质原生分辨率输出（尤其用于 `>=2.0× ISZ` / `0.7× UW` / 前摄及手动切换 12M 的场景），保留现有 Stage-1 亚像素傅里叶 MFSR + RCD 即可获得最佳速度/画质比；需要极致解析力时直接使用默认的 `27M` 模式。

---

## 4. 系统默认相机 Intent 注册与真机验证

- 在 [`AndroidManifest.xml`](../app/openisp/AndroidManifest.xml) 中为 `.ui.MainActivity` 注册标准 `android.media.action.STILL_IMAGE_CAMERA` 与 `android.media.action.STILL_IMAGE_CAMERA_SECURE`（不声明未实现回传结果的 `IMAGE_CAPTURE`，避免影响第三方 App 调起拍照；零修改 `AGC 9.6` 与系统相机）。
- 真机 `cmd package query-activities -a android.media.action.STILL_IMAGE_CAMERA --brief` 已确认列出 `com.sm8650.openisp/.ui.MainActivity`；版本升级至 `v1.1.0-iq-adaptive`（`versionCode=4`）。
- 实测 `DAY0_REPORT: SELF_TEST=PASS`（Adreno 750 OpenCL + Hexagon HTP v75 `ION_ZERO_COPY`，主模型 `1.316 ms/tile`、ISZ 模型 `1.388 ms/tile`），`BURST_DONE` 实测 `n_eff=6.580[6.46..6.93]`、热态 Stage-2 墙钟 **`172.5–181.2 ms`**。
