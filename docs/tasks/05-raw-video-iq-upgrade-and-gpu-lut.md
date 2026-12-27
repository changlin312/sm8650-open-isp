# T05 — RAW 视频画质升级（RCD-lite + 线性域 TNR + 陀螺仪 EIS）与 M8 GPU 3D LUT `SpectraLab`

> **运行环境**：离线编码 + 后续魅族 21 真机压测（**GPU 帧时严格红线：`≤ 10–12 ms` @ 30fps**，为 OS SurfaceFlinger 与长录散热留足 `≥ 60%` 余量）  
> **建议分支**：待 T03/T04 合入 `main` 后，从 `main` 切出 `feat/rawvideo-iq-and-gpu-lut`

---

## 1. 任务背景

- **硬件约束实证**：
  - 魅族 21 探针已确认全镜头 RAW10/RAW_SENSOR 锁定 `30fps`（`33.33 ms` minFrameDuration，无 60fps RAW 模式），`c2.qti.hevc.encoder` 上限 `160 Mbps` / `3.92M blocks/s`；
  - 4:3 Open Gate `3840×2880@30fps` HLG10 RAW 视频当前单帧 GPU 耗时 **`4.9–5.5 ms`**（对比 `33.3 ms` 有 **`~27.8 ms`** 空余）。
- **核心原则**：因为 Adreno 750 GPU 与操作系统 UI/合成器共享，本任务必须严格控制 GPU 增量，先通过 **Pass 0+1 融合** 省出 `1.0–1.5 ms`，再在总帧时 **`≤ 10–12 ms`** 的安全天花板内叠加高 ROI 画质算法。
- **M8 `SpectraLab` 顺带解锁**：当前 `engine/develop/isp_stage3.cpp`（`RAW_PIPE_MODE_FILM_SIM`）仍是旧 CPU Malvar 实现且有 LSC `[0,1]` 钳位导致的高光洋红 Bug；将其迁移至已融合的 OpenCL `s3_develop_hncs_hdr` + `image3d_t` `33×33×33` 硬件三线性 3D LUT 仅需 **`< 2 ms`** GPU。

---

## 2. 具体要做的事情

1. **Pass 0 + Pass 1 融合（先省带宽与帧时）**：
   - 将 RAW10 解包 + 扣黑电平 + LSC 采样直接融合进 Pass 1 去马赛克着色器，消除 `bayerLinTex`（`R16F`, `22.2 MB` VRAM / `44.4 MB/帧` DRAM），预计省 **`1.0–1.5 ms`**。
2. **RAW 视频画质三件套（目标增量 `+3.5–5.5 ms`，总帧时控在 `~8–10 ms`）**：
   - **定向去马赛克（RCD-lite / Hamilton-Adams）+ 轻量 FCS/紫边消除**：替换当前 Malvar 5×5，根治建筑/树叶拉链与彩边（预计 `+1.5–2.2 ms`）；
   - **径向多项式横向色差矫正（TCA）**：在 Pass 1 采样 R/B 通道时做轻量径向坐标缩放，零额外带宽（预计 `+0.2–0.4 ms`）；
   - **线性域陀螺仪/SAD 门控时域降噪（TNR）**：在 BT.2020 线性域维护 1 帧历史缓冲（优先 A/B 测试 `R11G11B10F` `44 MB` vs `RGBA16F` `88 MB`），高 ISO（`≥ 400`）时做运动门控 EMA 时域降噪，彻底改善暗光视频噪点且杜绝拖影/涂抹（预计 `+1.5–2.5 ms`）；
   - **陀螺仪 + 卷帘快门网格 EIS**：在 Pass 2 采样 UV 时叠加轻度裁切（如 6–8%）与旋转/卷帘网格补偿，使设置中的 `视频防抖（EIS）` 同步支持 `视频`（Mode 2）与 `实况`（Mode 3）（预计 `+0.3–0.6 ms`）。
3. **M8 `SpectraLab` GPU 3D LUT 管线**：
   - 在 `engine/gpu/stage3_kernels.cl.h` 与 `hdrplus_opencl.cpp` 中为 `s3_develop_hncs_hdr` 增加可选 `33×33×33` `.cube` 3D LUT（287 KB）+ 轻度亮度加权胶片颗粒 + 暗角 + 可选高光 Halation；
   - 废弃旧 CPU Malvar `isp_stage3.cpp` 路径，使胶片模拟同样享受全量 GPU RCD + MFSR 27MP + Display P3 Ultra HDR + 原生 `libultrahdr` EXIF 封装。

---

## 3. 验收门禁（Done Definition）

- [ ] 4:3 Open Gate `3840×2880@30fps` RAW 视频实测单帧 GPU **`≤ 11.0 ms`**，连续录制 5 分钟 `0` 丢帧、系统 UI 切换流畅无卡顿；
- [ ] 暗光 ISO 1600–6400 RAW 视频噪点显著下降、无运动拖影；边缘拉链与紫边明显减弱；
- [ ] M8 GPU 3D LUT 胶片模拟在 27MP 下额外耗时 **`< 5 ms`**，无高光洋红断层；
- [ ] 产出真机对比与温升报告 `reports/rawvideo_iq_and_spectralab.md`。
