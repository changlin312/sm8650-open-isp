# app/

移动端应用目录。

- [`raw_burst_capture/`](raw_burst_capture/)：Phase 1 极简独立包名（`com.sm8650.rawburst`）零处理 Camera2 多帧 RAW 连拍采集工具，用于采集 Phase 1 离线盲测所需的纯净 DNG 序列。
- Phase 3 正式拍照外壳将在 Phase 2 `raw_pipe_cli` 验收通过后接入 `libmyrawpipe.so`。
