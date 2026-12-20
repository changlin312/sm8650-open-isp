# scripts/

真机调试、压测与数据采集脚本目录。

| 子目录 | 权限级别 | 用途 |
| :--- | :--- | :--- |
| `phase0_probe/` | **只读（Read-Only）** | 魅族 21 `/dev/fastrpc-cdsp`、`cdsprpcd`、`SELinux`、Camera2 RAW 能力与 CFA 摸底 |
| `qnn_bench/` | 推送测试（独立临时目录） | `qnn-net-run` 推送至 `/data/local/tmp/sm8650_open_isp/` 压测 HTP v75 耗时与发热 |
| `data_capture/` | 只读拉取 + 本地归档 | 连拍多帧 RAW 拉取、场景命名归档、EXIF/DNG 元数据校验 |

> 所有 `.sh` 脚本必须保持 `LF` 换行（`.gitattributes` 已保护），严禁触碰设备安全红线目录（见根目录 [AGENTS.md](../AGENTS.md)）。
