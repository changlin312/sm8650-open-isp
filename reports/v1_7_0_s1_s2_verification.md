# `v1.7.0-s1-s2` + `PMRID-HP3-v2` 真机验证报告（T04）

> **设备**：SM8650 (`pineapple`, `461QYFDQ2247V`)  
> **分支**：`exp/npu-pmrid-v2-distill`（基于 `perf/s1-s2-pipeline-ultrahdr @ f1726c6`）  
> **APK**：`sm8650-openisp.apk`（`43.18 MB`，已接入 `pmrid_hp3_v2_w8a16_v75.bin`）

---

## 1. 核心门禁汇总

| 门禁项 | 结果 | 关键实测数据 |
| :--- | :---: | :--- |
| ARM64 `test_core_cpu` | **PASS** | **`24/24`** `[ALL HOST CORE TESTS PASSED]` |
| `PMRID-HP3-v2` 独立 HTP v75 压测 | **PASS** | 稳态 **`1.81 ms/tile`** (excl. wait)，`63 tiles` 端到端 `662 ms`，`126 tiles` `1,197 ms` |
| `PMRID-HP3-v2` 真机量化精度 | **PASS** | 平均线性 PSNR **`86.84 dB`**（vs PyTorch FP32），max `\|bias\| = 0.02665 DN`，Root vs `shell` **0.000000 DN Bit-Exact** |
| App 冷启自检 (`untrusted_app_34`) | **PASS** | `SELF_TEST=PASS`, `opencl_ok=1` (Adreno 750), `npu_ok=1 mem=ION_ZERO_COPY`, `graph=pmrid_hp3_v2_fp32`, `init_ms=185.45` |
| 待机 / 拍照后内存 | **PASS** | 待机 `PSS = 194.3 MB` / `RSS = 348.2 MB`；连拍后 `PSS = 524.2 MB` / `RSS = 648.6 MB` |
| 机身温升（HTP 持续 126-tile 压测） | **PASS** | `skin`: `33.43 → 33.49 °C` (`+0.06 °C`)，`battery`: `30.0 → 30.0 °C` |

---

## 2. 27MP Ultra HDR 与 Live Photo 实拍样张核验

| 文件 | 分辨率 | GainMap (1/4) | ICC / ISO 21496 | EXIF | 结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `OPENISP_20261228_202508_1.0x_HDR.jpg`（横拍） | `6000×4500` | `1500×1125` `L` | `600B` P3 / `True` | `ISO 1963`, `1/40s`, `Orient=1` | **PASS**：锐利自然、零条纹零偏色 |
| `OPENISP_20261228_202514_1.0x_HDR.jpg`（竖拍） | `4500×6000` | `1125×1500` `L` | `600B` P3 / `True` | `ISO 2816`, `1/60s`, `Orient=1` | **PASS**：方向正确、暗部纯净（墙面轻微横纹为室内 LED 频闪） |
| `OPENISP_LIVE_20261228_202538_1.0x_HDR.jpg`（实况） | `3000×4000` | `750×1000` `L` | `600B` P3 / `True` | `ISO 666`, `1/50s`, `Orient=1` | **PASS**：总大小 `7.28 MB` (`< 10 MB`)，内嵌 MP4 `2560×1920 @ 30.23 fps` / `92 frames` / `3.04s` |

---

## 3. Step C：实况照片封面 vs 视频亮度对齐标定

在 `OPENISP_LIVE_20261228_202538_1.0x_HDR.jpg` 上对齐静态封面与内嵌 MP4 第 46 帧（`corr=0.9927`）实测：
- 静态封面 SDR linear：`mean = 0.1913`, **`p50 = 0.1434`**, `p90 = 0.4914`
- 内嵌视频 HLG10 raw linear：`mean = 0.1296`, **`p50 = 0.1015`**, `p90 = 0.2900`
- 差距：`p50` 偏暗 **`1.413× (+0.50 EV)`**

**修复措施**（[`LivePhotoController.java`](../app/openisp/src/com/sm8650/openisp/livephoto/LivePhotoController.java)）：
- 将 `exposureGain = 0.56f * globalScale` 先调至 `0.76f`（实拍反馈视频略亮于封面），现收敛至几何中点 **`0.65f * globalScale`**（$\sqrt{0.56 \times 0.76} \approx 0.652$，约 `+0.24 EV`），兼顾 ColorOS 相册 HLG10 渲染亮度与 `k=0.25` 高光滚降。

---

## 4. 已知待观察项

- 切回前台时偶发 `startPreviewRepeating failed: Session has been closed` 无害竞态（下一帧立即恢复 `RAW_HLG10` 预览）；
- `2.0x ISZ` 模型仍为 `pmrid_hp3_isz_v1`，后续建议基于 `pmrid_hp3_v2_best.pth` 热启动微调 `pmrid_hp3_isz_v2`；
- 待用户实拍验证 `+0.49 EV` 实况对齐观感后，再决定是否将 `exp/npu-pmrid-v2-distill` 合并回 `main`。
