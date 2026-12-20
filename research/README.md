# research/

Phase 1 PC 端离线盲测工作区（Python + PyTorch + `rawpy` + OpenCV + ONNX）。

- `configs/`：YAML 实验配置（每次盲测固定输入场景、融合参数、噪声折算系数与残差混合 `α`）。
- `src/`：前处理、多帧对齐/融合、模型推理封装、指标计算与 100%/200% 局部拼图对比工具。
- 实拍多帧 RAW 与模型权重一律存放在 `../local_data/`，通过相对路径引用。
