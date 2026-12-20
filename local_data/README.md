# local_data/

本地大文件隔离区。**本目录下除本 `README.md` 外的所有内容均被 `.gitignore` 忽略，严禁提交到 Git。**

| 子目录 | 存放内容 |
| :--- | :--- |
| `raw_datasets/` | 魅族 21 实拍多帧 DNG 与 AGC 9.6 同场景对照文件 |
| `checkpoints/` | 下载或微调的 PyTorch / ONNX 预训练权重 |
| `qnn_binaries/` | 针对 SM8650 `HTP v75` 编译的 QNN context binary |
| `outputs/` | 离线盲测与 CLI 端到端输出 DNG / 全尺寸图 |

重要资产请在 `../manifests/` 记录来源链接与 SHA-256 校验值。
