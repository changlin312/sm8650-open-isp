# T01 — NPU 独占算力画质跃迁：`PMRID-HP3-v2` 教师蒸馏训练、4 场景盲测与 HTP v75 上车

> **运行环境**：纯 PC 离线（RTX 3060 Laptop 6GB + QAIRT `2.53.0`），无需连接手机  
> **建议分支**：从 `perf/s1-s2-pipeline-ultrahdr` 切出 `exp/npu-pmrid-v2-distill`  
> **目标设备**：骁龙 8 Gen 3 SM8650 Hexagon HTP v75（`8 MB VTCM`，Unsigned PD，`ION_ZERO_COPY`）

---

## 1. 任务背景

- **硬件余量结论**：Hexagon HTP v75 NPU 完全独立于 ColorOS 17 UI / SurfaceFlinger（不与系统争抢算力，可以放心吃满）。现役 `PMRID_HP3_ELD_v1`（`919.6K` 参数 / `1.17 GMACs` / `1.76 MiB` / 纯 HTP `1.07 ms/tile`）仅消耗了本机 Phase 0 已验证算力（`NAFNet-DeNoise`, `22.22 ms/tile`, `117.3 MiB`）的 **~4.8%**。
- **已完成的前置工作**（已在 `perf/s1-s2-pipeline-ultrahdr @ f93925e` 落地）：
  1. 新架构 [research/src/denoisers/pmrid_v2.py](../../research/src/denoisers/pmrid_v2.py)（`PMRIDv2Network`）：保持 `[1, 4, 256, 256]` NCHW `uFxp_16` 零改动契约，Encoder 扩宽 `2×`、瓶颈与 Decoder 扩宽 **`3×`**（`192→128→96→64→32`），`2.61M` 参数 / **`4.68 GMACs`**（`v1` 的 `4.0×`），100% 纯 HVX/HMX 原生算子；
  2. 参数化编译脚本 [scripts/qnn_export/compile_pmrid_v75.ps1](../../scripts/qnn_export/compile_pmrid_v75.ps1) 已实证可生成 SM8650 HTP v75 二进制 `local_data/qnn_binaries/pmrid_hp3_v2_w8a16_v75.bin`（**`3.91 MiB`**，远小于 `8 MB VTCM`，预计 `~3.5–4.5 ms/tile`，可被 S1 的异步 `MFSR 1.5x` 隐藏大部耗时）；
  3. 首次从零随机初始化在 6 张室内 `gt100` 上训练 80 epoch，验证集达到 **`58.562 dB`**（距离经过数千张 MegEngine RAW 预训练的 `v1` 基线 `58.840 dB` 仅差 `0.28 dB`）。
- **核心卡点**：训练数据仅 6 张干净 GT 图，从零训练缺少大规模纹理先验；需要通过 **`PMRID_HP3_ELD_v1` 教师蒸馏（Feature/Output Distillation）+ 更充分的数据增强/长周期训练** 让 `v2` 在保真度和暗光洁净度上**稳超 `v1`**。

---

## 2. 具体要做的事情

1. **升级 [research/src/eld/train_pmrid_v2.py](../../research/src/eld/train_pmrid_v2.py) 加入教师蒸馏与 EMA 权重**：
   - 加载冻结教师模型 `local_data/checkpoints/pmrid_hp3_eld/pmrid_hp3_eld_v1_best.pth`（结构见 `local_data/checkpoints/repos/PMRID-MegEngine/models/net_torch.py`）；
   - 前 40% epoch 加入退火蒸馏项 `w_kd * L1(pred_lin, teacher_lin)`（`w_kd` 从 `0.35` 余弦衰减至 `0.0`），后 60% epoch 完全由真实 GT 主导：`CharbonnierL1 + 0.30 * MultiScaleGradientL1 + 0.15 * ChromaConsistencyL1`；
   - 保持严格非生成式原则（严禁 GAN / VGG / Diffusion）；
   - 加入 **Model EMA（decay=0.995）** 与 **90°/180°/270° 对称旋转增强**（注意 RGGB 4 通道旋转时须保持通道语义一致：仅做水平/垂直翻转或转置+交换 Gr/Gb！）；
   - 将训练扩展至 `200–250 epochs`（RTX 3060 6GB AMP 约 15–18 分钟），目标 `val_psnr ≥ 59.10 dB`（超越 `v1` `58.840 dB` `+0.25 dB` 以上）且 `val_grad` 优于 `v1`。
2. **4 场景真实离线盲测 A/B（`v2` vs `v1`）**：
   - 复用/扩展 [research/src/eld/eval_pmrid_hp3_blind_test.py](../../research/src/eld/eval_pmrid_hp3_blind_test.py)，在 `night`、`isz21`、`indoor`、`backlit` 四个真实 8 帧 HDR+ 底片上对比 `v1` 与 `v2`：
     - 暗部噪声抑制（dB）
     - 细节 Sobel 梯度保留率（必须 `≥ 0.96`，绝不出现涂抹/塑料感）
     - 暗部色偏（`R-G` / `B-G` 均值偏差 `< 0.15 DN`）
     - 导出 200% 对比缩略图至 `reports/pmrid_v2_crops/` 并写对比报告 `reports/npu_pmrid_v2_blind_test.md`。
3. **QAIRT `2.53.0` `W8A16` 编译与 PC 量化精度校验**：
   - 运行：
     ```powershell
     powershell -ExecutionPolicy Bypass -File scripts/qnn_export/compile_pmrid_v75.ps1 `
       -ModelName pmrid_hp3_v2 `
       -OnnxPath local_data/checkpoints/pmrid_hp3_v2/pmrid_hp3_v2_256.onnx
     ```
   - 扩展 [scripts/qnn_export/verify_pmrid_w8a16_pc.py](../../scripts/qnn_export/verify_pmrid_w8a16_pc.py) 对 `pmrid_hp3_v2_w8a16.dlc` 跑 PC 端 QNN 仿真，门禁：**线性 PSNR `≥ 70.0 dB`**（vs PyTorch FP32）、无通道偏色。
4. **同步评估 `2.0× ISZ` 对应版本（可选加分项）**：
   - 若 `v2` 在 `1.0×` 达标，用 `pmrid_hp3_v2_best.pth` 热启动微调 `pmrid_hp3_isz_v2`（配置文件 `manifests/hp3_eld_noise_profile_2.0x.json`，利用 `noise_synth.py` 已内置的 3×3 空间相关噪声），编译 `pmrid_hp3_isz_v2_w8a16_v75.bin`。
5. **（可选）探索 `FP16` 激活编译对比**：
   - 验证 QAIRT `2.53.0` 对 `pmrid_hp3_v2` 编译 `--float_bitwidth 16` 的可行性与体积，评估是否能彻底消除低 ISO `uFxp_16` 高光饱和（`KSigmaSafeRange` 绕行）。

---

## 3. 验收门禁（Done Definition）

- [ ] `pmrid_hp3_v2` 固定验证集 `val_psnr > 58.84 dB` 且 `val_grad` 优于 `v1`；
- [ ] 4 场景盲测暗部降噪优于或持平 `v1`，细节保留率 `≥ 0.96`，200% 肉眼检查零涂抹/零色斑/零幻觉；
- [ ] `pmrid_hp3_v2_w8a16_v75.bin` 生成成功且 PC `W8A16` 仿真 `≥ 70.0 dB`；
- [ ] 更新 `manifests/checkpoints.sha256`（仅记录 SHA256，严禁将 `.pth/.onnx/.dlc/.bin` 提交至 Git！）与 `reports/npu_pmrid_v2_blind_test.md`。
- **注意**：在真机魅族 21 实测确认 `v2` 端到端耗时与观感均 PASS 前，先保留 `v1` 为默认，或通过设置项/构建开关支持一键切换。
