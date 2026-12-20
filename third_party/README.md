# third_party/

候选上游开源仓库清单（按需以 Git submodule 或固定 commit manifest 引入，避免直接复制大体积源码入库）：

| 组件 | 上游仓库 | 用途 |
| :--- | :--- | :--- |
| HDR+ 经典管线 | `https://github.com/timothybrooks/hdr-plus` | 金字塔对齐 + 频域维纳合并参考 |
| Sabre 手持多帧超分 | `https://github.com/Jamy-L/Handheld-Multi-Frame-Super-Resolution` | 2.1×/5× 变焦多帧核回归参考 |
| Android Camera2 + GPU 壳子 | `https://github.com/eszdman/PhotonCamera` | Camera2 RAW 获取、DNG 写入、GPU 着色器参考 |
| NPU 探路模型 | `qualcomm/NAFNet-DeNoise`（Qualcomm AI Hub / QNN 资产） | Phase 0 验证 SM8650 HTP v75 连通性与算力 |
| 路线 A RAW 降噪主力 | `https://github.com/MegEngine/PMRID` / `Jichao-Peng/PMRID-Pytorch` | 专为手机 NPU 设计的 4 通道 Bayer RAW 降噪 |
| 路线 B 联合去噪解拜耳 | `https://github.com/mgharbi/demosaicnet` | MIT 经典 Joint Demosaicking & Denoising |
