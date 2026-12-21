# Changelog

All notable changes and milestone decisions in `sm8650-open-isp` are documented in this file.

## [Unreleased]

### Planned
- Phase 2 QNN HTP v75 `W8A16` deployment (`scripts/qnn_export/`, `engine/`): ONNX export, `W8A16` per-channel quantization, SM8650 context binary compilation, PC accuracy gate, on-device HTP v75 latency benchmark, and C++ heterogeneous GPU+NPU engine.

## [0.2.0] - 2026-12-21

### Added
- **M2.2 — Phase 1 Offline Blind-Test Pipeline & ADR 0002** (`420cccc`..`361c98f`):
  - Modular linear-RAW pipeline (`research/src/`): `raw_io.py`, CUDA-accelerated `hdrplus_merge.py`, `tile_runner.py`, `develop.py`, `PMRID` & `DemosaicNet` wrappers with exact `GBRG` phase handling (`GBRG→RGGB` vertical flip, `GBRG→GRBG` 180° flip).
  - 4-scene blind test (`reports/phase1_offline_blind_test.md`) proving off-the-shelf `PMRID` oversmoothed micro-detail due to cross-sensor noise mismatch; recorded pivot to HP3 ELD calibration in `docs/adr/0002-phase1-blind-test-and-eld-calibration.md`.
- **M2.3 — `RawBurst v0.2.0` & Samsung HP3 `1.0x` ELD Noise Calibration** (`c222f77`..`916a3f1`):
  - Added 1-tap `DARK SWEEP` (`ISO 100..12800`) and `PTC SWEEP` (`ISO 100..6400`) + `gt100` scene tag to `app/raw_burst_capture/`.
  - Fixed Tukey-Lambda singularity via vectorized PPCC + 40-bin median Theil-Sen PTC regression + flicker guard + quadrature read-noise fit in `research/src/eld/calibrate_hp3_eld.py` and `noise_synth.py`.
  - Quarantined textured-wall first PTC sweep (`20261221_1710*`) and produced `manifests/hp3_eld_noise_profile_1.0x.json` & `reports/phase1_eld_calibration_1.0x.png`: `K(ISO) = 1.358e-4 * ISO - 0.0008 DN/e-` (`R² = 0.999992`, ~30% higher than factory DNG `NoiseProfile`), quadrature read noise `pre=1.450 e- / post=0.893 DN`, `sigma_row=0.041–0.162 DN`, `tukey_lambda=0.094`.
- **M2.4 — `PMRID_HP3_ELD v1` Fine-Tune & 4-Scene Blind Test PASS** (`fd60bdd`, `docs/adr/0003-pmrid-hp3-eld-v1-selection.md`):
  - Built lossless float32 `HDR+`-merged clean GT cache from 7 qualified `gt100` bursts (6 train + 1 val, `ISO_eff = 51.5–87.9`, excluding 3 backlit screen captures) via `research/src/eld/prepare_clean_gt.py`.
  - Fine-tuned `PMRID` on local RTX 3060 Laptop 6GB AMP (`152.5 s`, peak `518.9 MiB`, `L1 + 0.25 * MultiScaleGradientL1`, `ISO ∈ [400, 8000]`, `N_eff ∈ [1.0, 7.5]`): `val_psnr` improved **`56.87 → 58.84 dB` (`+1.97 dB`)**, `val_loss` **`-21.1%`**.
  - 4-scene 200% blind test (`reports/phase1_eld_v1_blind_test.md`): **`+1.42..+3.50 dB`** shadow noise reduction over `HDR+ Phys` while retaining **`0.956–0.991`** detail gradient ratio (adaptive `α`: **`0.961–0.992`**) vs off-the-shelf `PMRID`'s `0.849–0.935`, zero color cast/seams/hallucinations.

## [0.1.0] - 2026-12-21

### Added
- **M0 — Repository Baseline & Governance** (`d48d574`):
  - Monorepo skeleton (`docs/`, `scripts/`, `research/`, `engine/`, `app/`, `third_party/`, `manifests/`, `reports/`, `local_data/`).
  - Archived handover baseline at `docs/00-handover-baseline.md`, device safety & 5 engineering pitfalls in `AGENTS.md`, and ADR 0001.
  - Strict `.gitignore` (zero RAW/DNG/weights/binaries/SDK/keystore leaks) and `.gitattributes` (enforced LF line endings).
- **M1 — Phase 0 Hardware & HTP v75 Gate PASS** (`ae72c6e`..`bbc854c`):
  - Read-only device probe scripts (`scripts/phase0_probe/`) and Meizu 21 report (`reports/phase0_device_probe.md`).
  - Pinned QAIRT `2.53.0.261127` SDK (`manifests/sdk-versions.yml`) and verified `qnn-platform-validator` 3/3 PASS (HTP v75 root & non-root `shell`, Adreno 750 GPU).
  - Compiled `NAFNet-DeNoise (W8A16)` native QNN DLC to SM8650 `HTP v75` context binary (`117.3 MiB`, `socModel=57`, `dspArch=75`) and benchmarked on Meizu 21 (`22.22 ms/tile` HTP compute, `23.59 ms` RPC+QNN, `192 tiles ≈ 12.6 MP` in `7.03 s`, `+6.93 dB` PSNR gain, bit-exact root vs non-root parity).
- **M2.1 — RawBurst Capture `v0.1.1` & Verified 4-Scene Dataset** (`bdfd91e`..`79e2241`):
  - Standalone pure-Camera2 zero-processing locked RAW burst Android app (`app/raw_burst_capture/`, `com.sm8650.rawburst v0.1.1`) eliminating filename race condition.
  - PC-side pull and scientific DNG verifier (`scripts/data_capture/`).
  - Verified 4 formal 8-frame bursts (`night`, `isz21`, `indoor`, `backlit` — 32/32 frames PASS, `CFA=GBRG`, exposure drift ≤ `0.13%`, `0` duplicates, confirmed native `2.0× ISZ` at `2.1×` request) plus AGC 9.6 reference pairs (`manifests/phase1_dataset_inventory.yml`, `docs/data-contract.md`).
