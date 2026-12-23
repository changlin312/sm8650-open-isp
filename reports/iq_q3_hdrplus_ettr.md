# IQ Q3 — Google HDR+ 全帧统一欠曝（Auto-ETTR）与 Stage 3 局部暗部回拉报告

> **日期**：2026-12-23  
> **分支**：`feat/iq-q3-hdrplus-ettr` → `main`  
> **设备**：魅族 21（`M2461` / SM8650 `pineapple`）  
> **架构路线**：按用户确认采用 **Google HDR+ 经典全帧统一欠曝（Auto-ETTR）** 替代异曝光包围，实现零跨曝光鬼影、零快门模糊不匹配、零 LED 频闪断层，并 100% 复用 Stage 1 OpenCL HDR+ 维纳融合与 Stage 2 `PMRID_HP3_ELD` / `PMRID_HP3_ISZ_v1` 降噪冗余。

---

## 1. 核心改动清单

1. **Camera2 全帧统一欠曝（[`Camera2Controller.java`](../app/openisp/src/com/sm8650/openisp/camera/Camera2Controller.java)）**
   - 在自动曝光（`!isoLocked && !shutterLocked && !evLocked`）且开启 HDR（`hdrHeadroomStops > 0.01f`）时，依据预览测光 ISO 自动计算统一欠曝量 `ettrEv`：
     - `ISO ≤ 200`（晴天/强逆光/高反差户外）：**`-1.25 EV`**（物理高光保护余量 `+1.25 EV`）；
     - `200 < ISO ≤ 800`：线性过渡 `-1.25 → -0.50 EV`；
     - `800 < ISO < 1600`：线性过渡 `-0.50 → 0.00 EV`；
     - `ISO ≥ 1600`（夜景/弱光）：**`0.00 EV`**，绝不牺牲暗光光子。
   - 优先压短快门（减少手持拖影），触底后再降 ISO；帧 0 读回实际 `SENSOR_SENSITIVITY × SENSOR_EXPOSURE_TIME`，精确反算 `actualEttrGain` 并合入 `burstPostRawBoost`，零 ABI 破坏。
   - 16-bit DNG 原生保存未裁剪的物理欠曝底片（保留完整高光）。
2. **Stage 3 线性曝光回拉与自适应局部暗部提亮（[`hdr_iso21496.h`](../engine/develop/hdr_iso21496.h)、[`hdr_iso21496.cpp`](../engine/develop/hdr_iso21496.cpp)、[`raw_pipe_api.cpp`](../engine/api/raw_pipe_api.cpp)）**
   - 将 `exposure_scale` 上限由 `2.5×` 放宽至 `4.0×`（支持高达 `+2.0 EV` 欠曝无损回拉）。
   - Pass 1b 新增 `1/16` 分辨率对数亮度 2-pass 可分离 5-tap 高斯底图与无光晕局部暗部提亮（`local_shadow_lift`）：仅在大光比场景（`dr_stops ≥ 3.0`）或 Auto-ETTR 触发时平滑提亮暗部（最高 `+0.55 EV` / `1.46×`），深黑锚定 `0`、中间调与高光不动、零分带接缝。

---

## 2. 验证结果

### 2.1 SM8650 ARM64 真机核心单测（`test_core_cpu`，15/15 PASS）
- **`[TEST 15] ETTR(-1.25EV)`**：
  - 中间调精准回拉：`mid = 123 → 121`
  - 局部暗部无光晕提亮：`sh_lift = 40 → 51`（**`+11` sRGB 阶**）
  - SDR 高光云层/天空分离度：`6 → 10`（**`+67%`**）
  - ISO 21496-1 Gain Map `ratio_max`：**`1.898 → 2.430`**（实测物理高光余量再增 **`+0.36 EV`**）

### 2.2 魅族 21 真机端到端 APK 实测
- 暗桌弱光（`ISO 12800`）自动保护光子：`OPENISP_BURST_START ... iso=12800 expNs=70000000 ettrEv=0.00 ettrGain=1.00x`。
- 8 帧 12MP 全管线：`total = 2375.2 ms`、`s2_npu = 87.0 ms`、`s3_dev = 811.4 ms`、`verified_gm = true`。
