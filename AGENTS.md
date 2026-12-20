# AGENTS.md — sm8650-open-isp 协作与安全规范

本文档适用于所有在本仓库工作的开发者与 AI 助手。开始任何真机操作、模型实验或代码修改前，请务必遵守以下规则。

---

## 1. 设备安全红线（不可违背）

1. **严禁触碰**手机已稳定的 3 个 HDR 模块：`mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo`。
2. **严禁触碰**底层分区与镜像：`boot`、`init_boot`、`vbmeta`、`DTBO`。
3. **严禁修改或删除** `/sdcard/DCIM/Camera/` 用户相册与原厂备份镜像。
4. **严禁破坏**现役主力相机 `AGC 9.6` 及 `/data/adb/modules/mz21_cam_unlock/`（`v0.2.5-proto`）配置。
5. **隔离验证原则**：本管线优先以独立 CLI（如 `qnn-net-run`、`raw_pipe_cli`）和独立包名 App 验证；涉及真机的摸底脚本必须标注只读/写入属性。

---

## 2. 五大核心工程深水坑（务必提前规避）

1. **RAW 域严禁暴力全 INT8 量化**：线性 RAW 暗部集中在极小数值区间，激活值强行 INT8 会造成断层、色块与偏绿。8 Gen 3 HTP v75 上必须使用 **`W8A16`** 或 **`FP16`**。
2. **Bayer RAW 分块必须偶数坐标对齐**：做 Overlap-Tile 切块时，每个 tile 左上角 `(x, y)` **必须为 2 的倍数**（或打包为 4 通道 `H/2 × W/2 × 4`），防止 `RGGB` 排列错位导致整块颜色崩坏；边缘必须使用重叠区（如 `32px`）羽化混合消除拼缝。
3. **多帧融合后的噪声等级必须折算缩放**：单帧 RAW 降噪模型按单帧噪声分布训练；Stage 1 经过 $N$ 帧对齐合并后，底片实际噪声显著降低（理论约降至单帧的 $1/\sqrt{N_{\text{eff}}}$）。传入 `σ` / `k-Sigma` 时绝不能直接照搬原始单帧 ISO 参数，否则会过度涂抹真实细节。
4. **冻结每个模型的输入/输出数据契约**：明确是否扣黑电平、是否归一化到 `[0, 1]`、是否预乘白平衡增益、以及三星 HP3 在 `1×` 与 `2.1× ISZ` 下的 CFA 排列一致性。详见 `docs/data-contract.md`。
5. **保留零成本防“塑料感”兜底——残差混合（Detail Blending）**：Stage 2 末尾保留 `Final = (1 - α) * GPU_Merged + α * NPU_Denoised`（支持按亮度自适应，暗部 `α` 偏大、亮部偏小）。

---

## 3. 仓库与文件治理规范

1. **大文件零入库**：
   - `.dng` / `.raw` / `.tif` / `.pth` / `.ckpt` / `.onnx` / `.tflite` / `.dlc` / `.bin` / `.so` / `.apk` / 压缩包与 SDK 一律放入 `local_data/`（被 `.gitignore` 忽略），严禁 `git add -f`。
   - 外部预训练权重、测试集与 QAIRT SDK 版本来源统一在 `manifests/` 中以清单 + SHA256 记录。
2. **跨平台换行**：
   - 所有源码、脚本、配置与文档强制使用 `LF` 换行（由 `.gitattributes` 保护），防止 Windows `CRLF` 破坏 `adb shell` 脚本。
3. **目录职责清晰**：
   - `scripts/`：真机自动化脚本，按阶段划分（`phase0_probe/` 只读探针、`qnn_bench/` 压测、`data_capture/` 采图归档）。
   - `research/`：PC 端 Python/PyTorch 离线盲测代码与 YAML 配置。
   - `engine/`：端侧 C++/NDK 引擎代码（`core/`、`gpu/`、`npu/`、`cli/`）。
   - `docs/adr/`：重大架构与选型决策记录（ADR）。
   - `reports/`：每次阶段门禁与重要压测产出的 Markdown 结论与轻量对比缩略图。
   - 严禁在仓库根目录堆积临时实验脚本或输出文件。
4. **分支与提交规范**：
   - `main` 始终保持干净、可复现。
   - 新工作从 `main` 切分支（如 `feat/phase0-probe`、`exp/phase1-pmrid`、`docs/update-contract`）。
   - 提交信息使用 Conventional Commits 前缀：`docs:`、`feat:`、`fix:`、`exp:`、`chore:`。
5. **审美与算法红线**：
   - 禁止引入 GAN / Diffusion / 生成式超分模型做多帧纹理重建。
   - `docs/00-handover-baseline.md` 为交接基线原稿归档，后续变更请更新对应专题文档或新增 ADR，不要覆盖原稿历史记录。
