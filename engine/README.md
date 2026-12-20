# engine/

Phase 2 端侧跨平台 C++ / Android NDK 引擎（编译目标：`raw_pipe_cli` 与 `libmyrawpipe.so`）。

- `core/`：DNG 读写封装、偶数对齐 Overlap-Tile 切块与羽化、残差混合 `α`
- `gpu/`：Adreno 750 Vulkan Compute / OpenCL 多帧对齐与 HDR+ / Sabre 融合
- `npu/`：Qualcomm QNN HTP v75 推理后端（`W8A16` / `FP16` context binary）
- `cli/`：独立命令行工具 `raw_pipe_cli` 入口（输入多帧 DNG → 输出合成降噪后 DNG）
