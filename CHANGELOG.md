# Changelog

All notable changes and milestone decisions in `sm8650-open-isp` are documented in this file.

## [Unreleased]

### Added
- **M0 (Repository Initialization)**:
  - Created `sm8650-open-isp` monorepo skeleton (`docs/`, `scripts/`, `research/`, `engine/`, `app/`, `third_party/`, `manifests/`, `reports/`, `local_data/`).
  - Archived handover document verbatim at `docs/00-handover-baseline.md`.
  - Added `AGENTS.md` enforcing Meizu 21 device safety red lines, 5 engineering pitfalls, and Git/file governance rules.
  - Added `.gitignore` (blocking RAW/DNG, weights, compiled binaries, SDKs, and `local_data/*` contents) and `.gitattributes` (enforcing LF line endings).
  - Added `docs/device-and-safety.md`, `docs/data-contract.md`, and `docs/adr/0001-heterogeneous-pipeline-and-excluded-paths.md`.
