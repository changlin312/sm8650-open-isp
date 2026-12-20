# manifests/

外部大文件资产（模型权重、实拍测试集、QAIRT SDK 版本、compiled context binary）的来源与 SHA-256 校验清单目录。

所有实际文件放在被 `.gitignore` 忽略的 `local_data/` 中，本目录仅提交轻量的清单文件（如 `checkpoints.sha256`、`sdk-versions.yml`），确保实验可复现且 Git 仓库保持轻快。
