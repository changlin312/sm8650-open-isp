# Changelog

All notable changes and milestone decisions in `sm8650-open-isp` are documented in this file.

## [Unreleased]

### Planned
- Phase 1 PC offline blind-test pipeline (`research/`): HDR+ physical merge, PMRID, DemosaicNet, and 200% crop comparison against AGC 9.6.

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
