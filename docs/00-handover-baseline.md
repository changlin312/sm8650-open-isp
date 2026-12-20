# 魅族 21（骁龙 8 Gen 3 / SM8650）开源异构计算摄影管线技术规划与交接文档

> **文档用途**：供新电脑 / 新会话直接接手，继续推进「**自建 / 复用开源算法的骁龙 8 Gen 3 GPU+NPU 异构多帧摄影管线**」（以下简称 **路线三**）的详细调研与分阶段落地。  
> **当前阶段**：**前期架构与选型规划已完成，尚未执行任何代码修改或手机端部署**。  
> **并行路线说明**：另一条并行路线（路线二：优化现有 `AGC9.6.19_V7.0.apk` 冷启动 / 取景框 / 性能调度）已在独立会话推进，作为**日常主力拍照与客观画质对照基线**；本路线专注探索「软硬件异构打通 + 100% 真实无脑补 + 参数完全可控」的开源自研/集成方案。

---

## 1. 目标硬件与系统环境现状

- **目标机型**：魅族 21（`M2461`）
- **核心 SoC**：高通骁龙 8 Gen 3（`SM8650` / `pineapple`）
  - **GPU**：Adreno 750（支持 Vulkan Compute / OpenCL）
  - **NPU / DSP**：Hexagon **v75** 架构（融合标量核 + **HVX** 1024-bit 向量 DSP + **HMX / HTP** 矩阵张量加速引擎，支持 `INT8` / `W8A16` / `FP16`）
- **主摄传感器与底层状态**：
  - 主摄：200MP 三星 HP3
  - 现役底层相机模块：`/data/adb/modules/mz21_cam_unlock/`（`v0.2.5-proto`，3 条单文件只读 bind-mount），主摄 **1× / 2.0× / 2.1× ISZ / 5×** 已调通且视场 1:1 居中。
- **当前系统环境（混搭 ROM，关键约束！）**：
  - `/system`：一加 15（`PLK110`）ColorOS 17 移植包
  - `/vendor`：魅族 21 原厂 `/vendor`（含魅族 CamX HAL、cDSP 固件、FastRPC 驱动 `cdsprpcd`）
  - 内核与 Root：Kernel `6.1.194`，**KernelSU `v3.3.1`（`su -c` 可用）**
- **设备安全红线（新电脑接手务必延续）**：
  - 严禁触碰手机已稳定的 3 个 HDR 模块（`mz21_hdr_pipe_2a`、`mz21_dv_proto`、`mz21_uhdr_photo`）及底层 `boot/init_boot/vbmeta/DTBO`；
  - 严禁修改 `/sdcard/DCIM/Camera/` 用户相册与原厂备份镜像；
  - 本路线优先使用独立 CLI / 独立包名 App 验证，不破坏现有 AGC 9.6 及 `mz21_cam_unlock` 配置。

---

## 2. 已排除的路线与核心结论（避免重复踩坑）

在前期讨论中，以下三条路径已完成可行性评估并明确**放弃**：

1. **❌ 将闭源 `AGC 9.6 / libgcastartup.so` 直接移植到 8 Gen 3 NPU**
   - `libgcastartup.so`（143.5 MB）是高度混淆的 ARM64 静态二进制；Pixel 6 之后（尤其 GCam 9.x）Google 已放弃高通 Hexagon HVX 后端，转向 Google Tensor（TPU/GXP），在骁龙上仅走 CPU (NEON/Halide) + GPU (OpenCL) 回退路径，无法将机器码转译为 Hexagon 指令。
   - 任何修改 `libgcastartup.so` 布局的操作都会导致 `.agc` 中的 `lib_custom_*` 十六进制补丁全部失效。
2. **❌ 从一加 15 官方 ROM 提取 `OplusCamera` 适配到魅族 21**
   - OPPO 相机是「瘦 App + 极胖的 `/vendor` & `/odm` 引擎（Oplus APS + 深度魔改 Oplus CamX HAL）」，与 GCam 的用户态独立算法架构完全相反。
   - 魅族原厂 `/vendor` 不认识 `com.oplus.*` 私有 Camera2 Vendor Tags，强行屏蔽报错只会退化为极差的标准单帧 Camera2 壳子；且一加 15 为骁龙 8 Elite Gen 5（`SM8850`）+ IMX906/JN5，离线编译的 HTP NPU 二进制和传感器标定与 SM8650 + HP3 完全不兼容，也不存在 LibPatcher 级参数自由度。
3. **❌ 引入 GAN / Diffusion / 生成式超分模型做多帧重建**
   - 会凭空编造不存在的纹理和伪细节，违背本项目的核心审美原则。

---

## 3. 核心设计原则与审美红线

1. **真实、自然、零 AI 脑补**：
   - 多帧细节重建**只采用纯物理/数学确定性方法**（HDR+ 频域维纳融合 / Sabre 手持多帧核回归）：光学拍清楚的细节通过多帧亚像素真实还原；本身对焦模糊或运动模糊的区域保持自然模糊，绝不靠 AI 瞎编纹理。
   - AI 仅用于**严格保真型（L1/L2 回归损失、非生成式）的 RAW 降噪或联合去噪解拜耳**。
2. **前中期不做复杂色彩与风格化**：
   - 现阶段主力日常拍照仍由 AGC 9.6 承担，其色彩已够用；本管线前中期以 **高纯净度 16-bit DNG（Bayer DNG 或 Linear RGB DNG）+ 极简预览 JPG** 作为核心交付物。
   - 这样既省去最耗精力的调色玄学，又能将产出的 DNG 与 AGC 9.6 的 DNG 放在 Lightroom / Darktable 中同参数像素级公平对照。
3. **站在开源巨人肩膀上，主攻软硬件打通**：
   - 尽量复用成熟开源算法与现成预训练权重，前期不从零炼丹；工程精力集中于 **Camera2 RAW 采集 + Adreno 750 GPU 加速 + Hexagon HTP v75 NPU 推理链路打通**。

---

## 4. 总体异构计算管线架构

结合 8 Gen 3 的硬件特点（Adreno 750 擅长像素级经典并行计算，Hexagon HTP v75 擅长规整卷积/张量推理），分工如下：

```text
[Camera2 多帧 RAW10/16 采集 (复用现有 1× / 2.1× ISZ HAL)]
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1：纯物理多帧对齐与重建  ──▶  Adreno 750 GPU (Vulkan/OpenCL) │
│ • 黑电平 / 坏点 / 镜头阴影基础校正                              │
│ • 金字塔分块对齐 + HDR+ 频域维纳合并（防鬼影首选）               │
│   或 Sabre 手持多帧各向异性核回归（2.1×/5× 变焦真实细节重建）    │
└─────────────────────────────────────────────────────────────┘
        │  输出：对齐融合后的单张高信噪比 16-bit Bayer RAW
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2：保真型 AI 降噪 / 联合解拜耳  ──▶  8 Gen 3 NPU (HTP v75)  │
│ • 路线 A（首选 MVP）：RAW-to-RAW 降噪（PMRID），保留 Bayer 形态  │
│ • 路线 B（备选盲测）：Joint Demosaic & Denoise（一步出线性 RGB） │
│ • 采用 Overlap-Tile 无缝分块 + 残差混合滑块 α 彻底杜绝“塑料感”   │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 3：极简交付（暂不做复杂调色）  ──▶  CPU / GPU 毫秒级封装   │
│ • 输出 16-bit DNG（路线 A 为 Bayer DNG；路线 B 为 Linear RGB DNG）│
│ • 附带极简线性矩阵 + Gamma 预览 JPG（或接 RCD 轻量去马赛克）     │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. 开源算法、预训练模型与高通工具链选型清单

### 5.1 多帧物理重建与移动端工程底座
| 组件 | 开源仓库 | 用途与参考价值 |
| :--- | :--- | :--- |
| **HDR+ 经典管线** | `timothybrooks/hdr-plus` (C++ / Halide) | 金字塔对齐 + 频域维纳合并最清晰参考；基于 Halide（未来甚至有编译到 Hexagon HVX 的潜力） |
| **Sabre 手持多帧超分** | `Jamy-L/Handheld-Multi-Frame-Super-Resolution` | 复现 Google SIGGRAPH 2019 论文，多帧 RAW 联合去噪/去马赛克/真实超分，契合 2.1×/5× 变焦 |
| **移动端 Camera2 + GPU 壳子** | `eszdman/PhotonCamera` (Android / OpenCL / Vulkan) | 最成熟的开源 RAW 多帧手机相机底座，含 Camera2 RAW 获取、DNG 写入、GPU 着色器封装 |
| **经典开源显影与调色储备（后期用）** | Darktable / RawTherapee / Google HDRNet | 后期可借鉴 **RCD / AMaZE** 去马赛克、**AgX / Filmic** 曲线、**Local Laplacian** 局部对比度及 `.cube` 3D LUT |

### 5.2 保真型 AI 模型候选（均带开源预训练权重，零 GAN 脑补）
| 模型 / 仓库 | 输入 → 输出 | 特点与优势 | 8 Gen 3 NPU 适配度 | 阶段定位 |
| :--- | :--- | :--- | :--- | :--- |
| **`qualcomm/NAFNet-DeNoise`**（基于 `megvii-research/NAFNet`） | sRGB → sRGB | 纯 PSNR 保真导向；**高通官方直接提供 ONNX 与 W8A16 QNN 资产** | **极高（开箱即用）** | **Phase 0 硬件探路石**：零模型转换成本验证 SM8650 HTP v75 连通性与算力 |
| **`MegEngine/PMRID`**（PyTorch 复现：`Jichao-Peng/PMRID-Pytorch`） | 4通道 Bayer RAW → 4通道 Bayer RAW | **专为手机 NPU 设计的量产级 RAW 降噪**；支持 `k-Sigma` 噪声归一化；自带 `torch_pretrained.ckp` | **高**（标准卷积/跳连，极其规整） | **路线 A 主力首选**：保留 16-bit Bayer DNG 最大自由度 |
| **`mgharbi/demosaicnet`** | Bayer RAW → 线性 RGB | MIT 经典 Joint Demosaicking & Denoising，网络简洁，自带 `bayer_noise` 预训练权重 | **中~高**（结构简单，易转 ONNX/QNN） | **路线 B 候选 1**：一步解决暗光彩斑与传统解拜耳伪色/拉链伪影 |
| **`trougnouf/rawnind_jddc`** / **`cig-skoltech/deep_demosaick`** / **`laulampaul/sgnet`** | Bayer RAW → 线性 RGB | 针对真实相机噪声与 Bayer 结构不均衡优化的联合去噪解拜耳方案 | **中**（需在 PC 验证后再评估裁剪/导出） | **路线 B 候选 2**：Phase 1 PC 离线盲测对比组 |
| **物理噪声建模与 AI-ISP 导航（后期可选）** | `TianngChen/ELD`、`DavidQiuChao/PBNFM`、`SonyResearch/raw_image_denoising`、`mv-lab/AISP`、`SintonZZ/Awesome-AI-ISP` | 如需针对魅族 21 三星 HP3 极暗光微调，只需拍黑场暗帧标定噪声参数合成训练数据，无需海量实拍配对 | — | Phase 4 按需微调与跟进最新 CVPR Mobile AI / NTIRE NPU 竞赛冠军方案 |

### 5.3 骁龙 8 Gen 3（SM8650 / HTP v75）官方部署工具链
1. **主力首选（原生 C++ 引擎控制力最强）**：**Qualcomm AI Engine Direct (QNN / QAIRT SDK)**
   - 通过 Qualcomm Package Manager (QPM) 下载；
   - 离线编译：`qnn-context-binary-generator` 针对 `SM8650 / HTP v75` 生成 context binary；
   - 端侧执行：`libQnnHtp.so` + `libQnnHtpV75Skel.so` + 命令行压测工具 `qnn-net-run`；
   - 量化工具：**AIMET**（高通开源量化库）。
2. **云端辅助工具**：**Qualcomm AI Hub (`aihub.qualcomm.com`)**
   - 可在线将 PyTorch / ONNX 模型编译并下发至云端真机骁龙 8 Gen 3 做耗时 profiling，大幅降低初期试错成本。
3. **高层 App 备选封装**：**LiteRT（原 TFLite）QNN Delegate**（`google-ai-edge/LiteRT/tree/main/litert/vendors/qualcomm`，Maven 依赖 `com.qualcomm.qti:qnn-runtime` 与 `qnn-litert-delegate`）或 **ONNX Runtime QNN EP**。
   - 注：LiteRT 上层封装省事，但对 16-bit RAW / W8A16 精细控制略弱于原生 QNN C++ API；建议 **Phase 0~2 直接用原生 QNN C++**。
4. **Hexagon SDK / FastRPC**：仅在未来确定要把非 AI 像素算子也搬到 HVX 向量 DSP 时再引入，前中期靠 Adreno 750 GPU + HTP v75 NPU 即可。

---

## 6. 分阶段可执行技术路线（带明确止损门禁）

遵循「**先验硬件 → 再验画质 → 再做端侧 CLI 引擎 → 最后接 App 壳子**」的顺序，每一步都能独立验收：

### Phase 0：魅族 21 混搭系统 NPU 硬件摸底（纯命令行，0 App 代码）
- **核心任务**：
  1. 连上魅族 21，在 `adb shell su` 下核查 `/dev/fastrpc-cdsp` 设备节点、`cdsprpcd` 进程、以及 `/vendor/lib/rfsa/adsp` 等 cDSP 运行依赖是否完整；
  2. 验证系统是否支持 **`CDSP_UNSIGNED_PD`**（免签名沙箱保护域）；
  3. 用 QAIRT SDK 的 `qnn-net-run` 直接加载现成的 **`qualcomm/NAFNet-DeNoise`（W8A16）**，在魅族 21 上实测 **HTP v75** 推理；
  4. 记录单个 `512×512` tile 延迟（ms）、内存峰值、连续跑 24 个 tile（约 12MP 整图）的总耗时与机身发热。
- **门禁标准**：确认 SM8650 HTP v75 在混搭 ROM 下稳定可用且 12MP 总推理耗时在可接受范围（目标几百 ms ~ 2s 内）。若混搭 `/vendor` 存在 FastRPC 权限/SELinux 阻断，优先在此步排查解决。

### Phase 1：PC 端“魅族 21 实拍 RAW 离线盲测选型”（先定画质）
- **核心任务**：
  1. 用魅族 21 采集 3~4 组典型难场景的连拍 RAW（每组 6~10 帧：极暗光高 ISO、2.1× ISZ 建筑细密纹理、室内织物/人像、大光比逆光），并同步用 AGC 9.6 同场景拍摄对照；
  2. 在 PC 端（Python + `rawpy` + PyTorch）搭建离线对照管线，横向盲测：
     - **组合 A**：`HDR+ / Sabre 合并` + `PMRID`（RAW 降噪）+ `RCD` 去马赛克
     - **组合 B**：`HDR+ / Sabre 合并` + `DemosaicNet` 或 `RawNIND-JDDC`（联合去噪解拜耳）
     - **组合 C**：纯 `HDR+ / Sabre 合并`（无 AI 基线，用于量化 AI 净收益）
     - **基线 D**：AGC 9.6 同场景输出（DNG 与 JPG）
  3. 放大 100%~200% 肉眼验收：重点检查是否存在假纹理、涂抹感、暗部彩噪、边缘伪色。
- **门禁标准**：敲定唯一 1 套画质自然、真实感达标的主力模型组合，并固化输入输出数据契约（CFA 排列、黑白电平、归一化公式、噪声参数缩放规则）。

### Phase 2：模型量化与手机端独立 C++ 命令行引擎（`raw_pipe_cli`）
- **核心任务**：
  1. 将 Phase 1 选定的模型导出 ONNX，用 QAIRT / AIMET 量化为 **`W8A16` 或 `FP16`** 并生成 SM8650 `v75` context binary，与 PC 端 FP32 输出对比 PSNR，确保量化无明显画质劣化；
  2. 编写跨平台 C++ / NDK 引擎（先做纯命令行工具 `raw_pipe_cli`）：
     - **GPU 模块（Vulkan Compute / OpenCL）**：实现多帧 RAW 预处理与 HDR+/Sabre 对齐融合（可借鉴/裁剪 `PhotonCamera` 或 `timothybrooks/hdr-plus`）；
     - **NPU 分块推理模块（QNN HTP v75）**：实现 Overlap-Tile（如 `512×512` + `32px` 重叠边界 + 汉宁/线性窗羽化融合）与残差混合参数 `α`；
     - **DNG 封装模块**：使用 `tinydng` / Adobe `dng_sdk` / `libtiff` 正确写入完整元数据（CCM、白平衡、黑/白电平、噪声配置等）。
  3. 在手机端实测：输入 8 张 12MP DNG → 输出 1 张合成降噪后 DNG，验收端到端耗时、峰值内存、温控与画质一致性。
- **门禁标准**：手机端 CLI 输出画质与 PC 端肉眼无异，端到端延迟与内存可控，0 崩溃/0 拼接接缝。

### Phase 3：移动端拍照外壳集成（极简可用 MVP）
- **核心任务**：
  1. 将 Phase 2 引擎编译为 `libmyrawpipe.so`；
  2. **低负担接入**：基于 `PhotonCamera` 替换后端，或写一个极简 Camera2 RAW 连拍采集 App（快门只管快速抓 N 帧 RAW，丢给后台 `.so` 静默合成并输出 DNG + 预览 JPG）；
  3. 暴露最实用的极客可调参数：连拍帧数、Sabre 超分开关（1× 关 / 2.1×+ 开）、**降噪混合比 `α`（可分暗部/亮部）**、纯光学轻锐化开关。

### Phase 4（远期可选）：HP3 传感器微调与色彩扩展
- 若通用预训练模型在三星 HP3 极限暗光下有残余固定模式噪声或轻微偏色，采用 **ELD 物理噪声建模**采集 HP3 黑场图做轻量 Fine-tune；
- 若后期希望直出高颜值 JPG，再将 Darktable 的 Filmic/AgX 曲线或 `.cube` 3D LUT 接到 GPU 尾端。

---

## 7. 五大核心工程深水坑（务必提前规避）

1. **坑 1：RAW 域严禁暴力全 INT8 量化**
   - 线性 RAW 的暗部信息高度集中在极小数值区间，激活值强行 INT8 量化会导致暗部色阶断层、色块与偏绿。
   - **规范**：8 Gen 3 HTP v75 务必使用 **`W8A16`（权重 8-bit、激活 16-bit）** 或 **`FP16`**。
2. **坑 2：Bayer RAW 分块裁剪必须“偶数坐标对齐”**
   - 做 Overlap-Tile 切块时，每个 tile 的左上角坐标 `(x, y)` **必须为 2 的倍数**（若已打包为 4 通道 `H/2 × W/2 × 4` 则天然对齐），否则 `RGGB` 排列错位会导致整块颜色彻底崩坏；同时边缘必须用重叠区羽化混合消除拼缝。
3. **坑 3：多帧融合后的噪声等级缩放（极其关键！）**
   - 单帧 RAW 降噪模型（如 PMRID / DemosaicNet）是按单帧传感器噪声分布训练的；而 Stage 1 经过 $N$ 帧对齐合并后，底片的实际噪声标准差已经大幅降低（理论约降至单帧的 $1/\sqrt{N_{\text{eff}}}$）。
   - **规范**：把多帧融合后的底片喂给 NPU 降噪模型时，**绝不能直接传入原始单帧 ISO 对应的噪声参数 `σ` / `k-Sigma`**，必须按实际融合有效帧数进行折算缩放（或作为可调系数暴露），否则模型会误判噪声极大而疯狂涂抹真实细节！
4. **坑 4：不同开源模型的输入数据契约不统一**
   - 必须明确每个模型的精确前处理要求：是否扣除黑电平、是否归一化到 `[0, 1]`、是否先乘白平衡增益、CFA 通道顺序（确认三星 HP3 在 1× 与 2.1× ISZ 下的 CFA 排列是否一致）。
5. **坑 5：防“塑料感”的零成本兜底方案——残差混合（Detail Blending）**
   - 在 Stage 2 末尾加入极简混合：`Final = (1 - α) * GPU_Merged + α * NPU_Denoised`（进阶可按像素亮度自适应：暗部 `α` 偏大如 `0.85`，亮部 `α` 偏小如 `0.15~0.25`），既保证暗部极度纯净，又保留亮部最自然的光学微粒与锐度。

---

## 8. 新电脑接手后的第一批行动清单

切换到新电脑并开启新会话后，建议直接把本文档提供给助手，并按以下顺序推进：

1. **确认新电脑基础环境**：
   - 安装 `adb`（验证连接魅族 21 及 `su -c` 权限）；
   - 准备 Python 环境（`PyTorch`、`rawpy`、`numpy`、`opencv-python`、`onnx`、`onnxruntime`）；
   - 注册/登录 Qualcomm 账号，通过 QPM 下载最新版 **QAIRT (QNN) SDK**（含 Android ARM64 与 Hexagon v75 库）及 **Android NDK**。
2. **明确第一步动作（推荐先跑 Phase 0）**：
   - 让新会话先做 **只读摸底**：检查手机 `/dev/fastrpc-cdsp`、`cdsprpcd`、`SELinux` 状态；
   - 跑通 `qualcomm/NAFNet-DeNoise` 在魅族 21 HTP v75 上的第一次 `qnn-net-run` 推理，拿到实测毫秒数，再展开 Phase 1 的 PC 端模型盲测。
3. **待补充讨论的技术细节（可随时在新会话细化）**：
   - QNN C++ API 与 LiteRT QNN Delegate 的详细接口对比；
   - Phase 0 完整 `adb` 检查命令与 `qnn-net-run` 实操脚本；
   - Phase 1 魅族 21 多帧 RAW 采集方式（是用 AGC 开启 RAW 连拍/保存多帧，还是用 OpenCamera / PhotonCamera 抓原始未处理连拍 DNG）。
