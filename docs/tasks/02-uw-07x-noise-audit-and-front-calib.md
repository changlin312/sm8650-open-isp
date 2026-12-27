# T02 — 多摄噪声标定修复：`0.7× UW` 异常复核与 `Front Cam 1` 标定方案

> **运行环境**：纯 PC 离线（原始标定 DNG 已全部存于 `local_data/raw_datasets/`）  
> **建议分支**：从 `main` 或 `perf/s1-s2-pipeline-ultrahdr` 切出 `fix/uw-noise-profile-calib`

---

## 1. 任务背景

全仓库深度体检在 [manifests/uw_eld_noise_profile_0.7x.json](../../manifests/uw_eld_noise_profile_0.7x.json) 中发现了 4 项明显的物理异常，且仓库中缺失 `0.7× UW` 的独立标定报告：

1. **`sigma_post_dn: 0.0001`**（第 15 行）：明显撞到正交读噪声拟合下边界；
2. **`tukey_lambda_median: -0.148`**（第 25 行）：极强重尾分布（对比 HP3 `1.0×` 为 `+0.094`、`2.0× ISZ` 为 `+0.046`），ISO 400 单点异常飙到 `+0.438`；
3. **ISO 100→1600 暗场读噪声跳变 `48×`**：`sigma_read_dn` 在 ISO 100 仅为 `0.0404 DN`、ISO 200 为 `0.056 DN`，而 ISO 1600 跳至 `1.9447 DN`（10-bit ADC 读噪声不可能只有 `0.04 DN`，高度疑似暗场黑电平被 HAL 截断/钳位于 `64`，导致左半分布被削平！）；
4. **`Front Cam 1` 无独立噪声表**：目前 `engine/api/raw_pipe_api.cpp` 在 `profile_slot=3`（前摄）直接借用 `0.7× UW` 的噪声表 + `HP3 1.0×` 模型。

**已探明的真机硬件参数**（`dumpsys media.camera` 实测）：
- **`Cam 3`（0.7× 超广角）**：`4208×3120`，`CFA = GBRG`，`whiteLevel = 1023`，`blackLevel = 64`，**`ISO 范围 = 100–1600`（HAL 硬件上限即为 1600）**；
- **`Cam 1`（前摄）**：`3280×2460`，`CFA = GRBG`，`whiteLevel = 1023`，`blackLevel = 64`，`ISO 范围 = 100–1600`。

**PC 本地已有原始数据集**（位于 `local_data/raw_datasets/`）：
- 暗场：`calib_dark_iso{100,200,400,800,1200,1600}_cam3_1.0x_20261223_1957*`（各 2 组）
- PTC：`calib_ptc_iso{100,200,400,800,1200,1600}_cam3_1.0x_20261223_1959*`（各 2 组）
- 实拍验证：`smoke_uw_cam3_1.0x_20261223_195116`、`smoke_front_cam1_1.0x_20261223_202146`

---

## 2. 具体要做的事情

1. **诊断 `Cam 3` 暗场 DNG 截断现象**：
   - 用 Python 检查 `calib_dark_iso{100,200,400,800,1200,1600}_cam3_*` 的原始 `uint16` 直方图、最小/中位/均值、等于 `black_level (64)` 的像素占比、以及帧间差值 `frame[i] - frame[j]` 的分布；
   - 确认 `ISO 100/200` 出现 `0.04 DN` 是否因 HAL 在 `64` 处单边截断（clamp-at-black-level）或存在强数字偏移。
2. **修复 [research/src/eld/calibrate_hp3_eld.py](../../research/src/eld/calibrate_hp3_eld.py) 的截断鲁棒拟合**：
   - 若证实单边截断，采用 **右半尾分布（`x > black_level`）或高 ISO (`400–1600`) 无截断区间 + 帧差法** 估计真实 `sigma_pre_e` / `sigma_post_dn` 与 `tukey_lambda`；
   - 重新生成 `manifests/uw_eld_noise_profile_0.7x.json` 与诊断曲线图 `reports/phase1_eld_calibration_0.7x.png`；
   - 编写独立标定与验证报告 `reports/uw_07x_noise_calibration.md`。
3. **验证 Stage-1 / Stage-2 在 `smoke_uw_cam3` 上的表现**：
   - 用更新后的 `uw_eld_noise_profile_0.7x.json` 检查 `KSigma` 在 `ISO 100..1600`、`N_eff = 1.0..10.0` 下是否合理（尤其是 `engine/tests/test_core_cpu.cpp` 的 `[TEST 1d]`）；
   - 同时检查 `engine/api/raw_pipe_api.cpp` 对 `1.0×` 主摄是否应开启 `override_s1_noise = true`（因 HAL `dng_k_dn` 比标定值低约 22%）。
4. **整理 `Front Cam 1` 标定采集清单**：
   - 检查 `smoke_front_cam1` 的 DNG 元数据（`NoiseProfile`、黑电平、LSC、`GRBG` 相位），确认 `bayer_tiler.cpp` 中 `GRBG` 路径是否需要补 NEON 加速；
   - 给出下次插手机时使用 `app/raw_burst_capture` 采集 `Cam 1` `DARK SWEEP` + `PTC SWEEP` 的精确操作步骤。

---

## 3. 验收门禁（Done Definition）

- [ ] 明确查清 `uw_eld_noise_profile_0.7x.json` 中 `sigma_post_dn=0.0001` 与 `0.04 DN` 的物理根因；
- [ ] 更新后的 `manifests/uw_eld_noise_profile_0.7x.json` 参数物理合理、曲线拟合残差正常；
- [ ] `reports/uw_07x_noise_calibration.md` 落地且 `test_core_cpu` `[TEST 1d]` 全通过；
- [ ] 仓库根目录及 `manifests/` 保持干净（无大文件入库，LF 换行）。
