# research/

Phase 1 PC 端离线盲测工作区（Python 3.11 + CUDA PyTorch + `rawpy` + OpenCV）。

## 环境搭建（RTX 3060 CUDA 隔离环境）
> Windows 下务必设置 `$env:PYTHONNOUSERSITE="1"`，防止全局 user-site 的 CPU 版 PyTorch 覆盖 Conda 环境里的 `cu124` CUDA 版本。
```powershell
conda env create -f research\environment.yml
$env:PYTHONNOUSERSITE="1"
C:\Users\17996\anaconda3\envs\sm8650-research\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## HP3 ELD 物理噪声标定与 RTX 3060 轻量微调
```powershell
$env:PYTHONNOUSERSITE="1"
$py="C:\Users\17996\anaconda3\envs\sm8650-research\python.exe"
# 1. 拟合暗场 + 平场 PTC 噪声曲线
& $py research\src\eld\calibrate_hp3_eld.py --zoom 1.0
# 2. 基于真实 HP3 ELD 物理噪声 + 保真梯度损失在 RTX 3060 上微调 PMRID
& $py research\src\eld\finetune_pmrid_hp3.py --profile manifests\hp3_eld_noise_profile_1.0x.json --gt-dir local_data\raw_datasets\hp3_clean_gt
```

## 目录结构
- `configs/phase1_default.yaml`：盲测场景、HDR+ 频域融合、Overlap-Tile 分块与残差混合 `α` 参数。
- `src/raw_io.py`：魅族 21 HP3 `GBRG` 16-bit 无压缩 DNG 读写、4 通道 `[R, Gr, Gb, B]` 打包/解包、16-bit 全动态范围 DNG 回写。
- `src/hdrplus_merge.py`：纯物理 HDR+ 4 层金字塔对齐 + 2D DFT 频域维纳融合（CUDA 加速，输出经验有效帧数 `N_eff`）。
- `src/tile_runner.py`：偶数坐标对齐 Overlap-Tile 推理与羽化融合 + 亮度自适应残差混合 `α`。
- `src/develop.py`：中性线性显影（`rawpy` RCD/DCB + Linear-RGB-to-sRGB）与 200% 局部拼图生成。
- `src/denoisers/`：`PMRID`（`GBRG → RGGB` + `k-Sigma` + `1/sqrt(N_eff)` 噪声折算）与 `DemosaicNet`（`GBRG → GRBG`）封装。
- `src/run_phase1_blind_test.py`：4 组实拍场景横向盲测主入口。

## 运行命令
```powershell
C:\Users\17996\anaconda3\envs\sm8650-research\python.exe research\src\run_phase1_blind_test.py --config research\configs\phase1_default.yaml
```
输出全尺寸 16-bit DNG 位于 `local_data/outputs/phase1_blind_test/`（已 `.gitignore`），轻量 200% 局部对照拼图位于 `reports/phase1_crops/`。
