# Phase 2B — `PMRID_HP3_ELD v1 W8A16` 魅族 21 真机 HTP v75 基准报告

- **日期**：2026-12-21
- **设备**：魅族 21（`M2461` / SM8650 `pineapple` / Hexagon `HTP v75` Unsigned PD，混血 ROM `/system` ColorOS 17 + `/vendor` Meizu 21 stock）
- **运行时**：QAIRT `2.53.0.261127`，`perf_profile=burst`，`rpc_control_latency=100`，`4 HVX threads`，隔离目录 `/data/local/tmp/sm8650_open_isp/pmrid_bench/`
- **模型**：`pmrid_hp3_eld_v1_w8a16_v75.bin`（**`1.76 MiB`**, `[1,4,256,256]` = `512×512` Bayer tile, `uFxp_16` 激活 + INT8 per-channel 权重）

## 1. 延迟与 12MP 吞吐量（对比 Phase 0 `NAFNet`）

| 指标 | Phase 0 `NAFNet-DeNoise` (`117.3 MiB`) | Phase 2B **`PMRID_HP3_ELD v1`** (`1.76 MiB`) | 提升倍数 |
| :--- | :---: | :---: | :---: |
| Context Binary 加载 | — | **`11.0–15.2 ms`**（RPC `11.8–15.9 ms`） | — |
| 单 tile 纯 HTP 计算（剔除等待） | — | **`1.028 – 1.046 ms`** | — |
| 单 tile HTP 执行（稳态 tile 2/3） | `22.22 ms` | **`1.070 – 1.089 ms`** | **`20.6×`** |
| 单 tile `QNN + RPC` 往返 | `23.59 ms` | **`1.245 – 1.259 ms`** | **`18.9×`** |
| 整幅 **12MP** 纯 NPU 算力估算 | `~4,266 ms` (192 tiles) | **`~67 ms`** (`63 × 1.07 ms`, 32px 重叠) | **`~63×`** |
| 12MP 含 `qnn-net-run` 磁盘 I/O 墙钟 | `7,027 ms` (192 tiles) | **`866 ms`** (63 tiles) | **`8.1×`** |
| `2 × 12MP` (126 tiles) 墙钟 | — | **`1,575 ms`**（增量 `709 ms / 63 tiles`） | — |

> 注：63 tiles 到 126 tiles 的增量墙钟 `709 ms` 主要耗在 `qnn-net-run` 逐 tile 读写 512 KB 文件的 Linux 文件系统开销上；在后续 Phase 2C C++ 引擎里改为常驻进程 + 共享内存（FastRPC/ION）零拷贝后，整幅 12MP 降噪将逼近 **`~75–90 ms`**。

## 2. 连续 194 Tiles（`4 + 1 + 63 + 126`）温升

| 传感器区域 | 测试前 | 测试后 | 温升 ΔT |
| :--- | :---: | :---: | :---: |
| `battery` | `28.0°C` | `28.0°C` | **`+0.0°C`** |
| `skin-msm-therm` | `30.61°C` | `30.63°C` | **`+0.02°C`** |
| `nsphvx-0 / 1` | `34.1°C` | `38.7°C` | `+4.6°C` |
| `nsphmx-0` | `33.7°C` | `37.6°C` | `+3.9°C` |
| `gpuss-0` | `32.5°C` | `36.8°C` | `+4.3°C` |

## 3. 真机精度与双路径 Bit-Exact 一致性（4 组实拍 HP3 测试 Tile）

### 真机 `SM8650 HTP v75 (Root)` vs `PyTorch FP32`

| 场景 | ISO | `N_eff` | Linear PSNR | MAE (DN) | MaxAbs (DN) | Bias R/Gr/Gb/B (DN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `night` | 1497 | 6.51 | **`77.58 dB`** | `0.0875` | `8.9413` | `-0.0008/+0.0463/+0.0073/+0.0119` |
| `isz21` | 1881 | 6.26 | **`74.66 dB`** | `0.1324` | `4.5920` | `-0.0115/+0.0603/+0.0063/+0.0199` |
| `indoor` | 1563 | 6.47 | **`75.47 dB`** | `0.0934` | `14.1275` | `-0.0008/+0.0526/+0.0110/+0.0110` |
| `backlit` | 1519 | 6.56 | **`82.47 dB`** | `0.0532` | `0.9887` | `-0.0063/+0.0286/+0.0068/+0.0046` |

- **真机平均 Linear PSNR：`77.55 dB`**（比 PC 仿真 `71.35 dB` 更高 **`+6.20 dB`**，超出 `48 dB` 门禁 **`+29.55 dB`**），平均误差仅 **`0.05–0.13 DN`**（`Gr` 通道偏置已从 PC 仿真的 `+0.12 DN` 降至 `+0.03–+0.06 DN`）。
- **Root vs Non-Root `shell (uid=2000)` 实机一致性**：
  - `max_abs_diff_k = 0.000000`
  - `max_abs_diff_dn = 0.000000 DN`
  - **100% Bit-Exact PASS**（证明普通非 Root Android 应用进程在 `SELINUX=Enforcing` 下同样可以通过 Unsigned PD 满血调用 `HTP v75`！）。

## 4. 下一步（Phase 2C — 端侧异构 C++ 管线原型）

既然 `HTP v75` 已经跑通 **`~1.07 ms/tile`（12MP 约 `67 ms`）+ `77.55 dB` 精度 + Non-Root Unsigned PD Bit-Exact**，下一步可在 `engine/` 构建最小闭环 C++/NDK 异构管线：
1. Adreno 750 OpenCL/Vulkan：解包 `GBRG` DNG → `GBRG→RGGB` 垂直翻转 → `HDR+` 金字塔块对齐与频域维纳融合 → `HP3 KSigma` 正变换分块；
2. Hexagon `HTP v75`（常驻 QNN C API Context + 零拷贝/复用缓冲）：连续执行 `63 tiles` `pmrid_hp3_eld_v1_w8a16_v75.bin`；
3. Adreno 750：`KSigma` 逆变换 → 余弦羽化拼接 → `RGGB→GBRG` 回写 → 输出干净 DNG（与 PC 端 `HDR+ Phys + PMRID_HP3_ELD v1` 逐像素核对）。
