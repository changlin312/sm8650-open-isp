# ==============================================================================
# sm8650-open-isp Phase 2C — On-Device C++ Heterogeneous Engine Benchmark
# Runs STRICTLY inside /data/local/tmp/sm8650_open_isp/engine_p2c/ as non-root shell (uid=2000).
# Does NOT touch /vendor, /system, /data/adb/modules, or /sdcard/DCIM/Camera.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe",
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$BuildDir = Join-Path $RepoRoot "local_data\build_android_arm64"
$OutDir = Join-Path $RepoRoot "local_data\outputs\phase2c_engine"
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$CliBin = Join-Path $BuildDir "raw_pipe_cli"
$ModelBin = Join-Path $RepoRoot "local_data\qnn_binaries\pmrid_hp3_eld_v1_w8a16_v75.bin"
$ProfileJson = Join-Path $RepoRoot "manifests\hp3_eld_noise_profile_1.0x.json"
$TileIn = Join-Path $RepoRoot "local_data\outputs\pmrid_input_night_u16.raw"
$MergedDng = Join-Path $RepoRoot "local_data\outputs\phase1_blind_test\night\02_hdrplus_physical.dng"
$PcFullDng = Join-Path $RepoRoot "local_data\outputs\phase1_eld_v1\night\05_pmrid_hp3_eld_v1_full.dng"
$PcAdaptDng = Join-Path $RepoRoot "local_data\outputs\phase1_eld_v1\night\06_pmrid_hp3_eld_v1_adapt.dng"
$BurstDir = Join-Path $RepoRoot "local_data\raw_datasets\night_cam0_1.0x_20261221_152055"
$RemoteDir = "/data/local/tmp/sm8650_open_isp/engine_p2c"

foreach ($req in @($CliBin, $ModelBin, $ProfileJson, $TileIn, $MergedDng)) {
  if (-not (Test-Path $req)) { throw "Missing required input: $req" }
}

$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  throw "No authorized ADB device connected."
}

Write-Host "Preparing remote dir: $RemoteDir"
adb shell "mkdir -p $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp $RemoteDir/model $RemoteDir/data/burst $RemoteDir/out"

$PushPairs = @(
  @($CliBin, "$RemoteDir/bin/raw_pipe_cli"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtp.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtpV75Stub.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnSystem.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so", "$RemoteDir/dsp/"),
  @($ModelBin, "$RemoteDir/model/pmrid_hp3_eld_v1_w8a16_v75.bin"),
  @($ProfileJson, "$RemoteDir/model/hp3_eld_noise_profile_1.0x.json"),
  @($TileIn, "$RemoteDir/data/pmrid_input_night_u16.raw"),
  @($MergedDng, "$RemoteDir/data/night_merged.dng")
)

foreach ($p in $PushPairs) {
  Write-Host "Pushing $(Split-Path -Leaf $p[0])..."
  adb push $p[0] $p[1]
  if ($LASTEXITCODE -ne 0) { throw "adb push failed for $($p[0])" }
}

if (Test-Path $BurstDir) {
  Get-ChildItem $BurstDir -Filter "frame_*.dng" | Sort-Object Name | ForEach-Object {
    Write-Host "Pushing burst $($_.Name)..."
    adb push $_.FullName "$RemoteDir/data/burst/$($_.Name)"
    if ($LASTEXITCODE -ne 0) { throw "adb push failed for $($_.Name)" }
  }
  $MetaJson = Join-Path $BurstDir "burst_meta.json"
  if (Test-Path $MetaJson) {
    adb push $MetaJson "$RemoteDir/data/burst/burst_meta.json"
  }
}

adb shell "chmod 755 $RemoteDir/bin/raw_pipe_cli && chmod -R a+rX $RemoteDir"

$RunSh = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
cd $RemoteDir
id

read_temps() {
  for tz in /sys/class/thermal/thermal_zone*; do
    t=`$(cat "`$tz/type" 2>/dev/null)
    v=`$(cat "`$tz/temp" 2>/dev/null)
    case "`$t" in
      *nsp*|*cdsp*|*battery*|*skin*|*gpuss*) echo "  `$t: `$v" ;;
    esac
  done
}

echo "===== THERMAL BEFORE ====="
read_temps

echo ""
echo "===== [1/4] TILE BENCH 63x (ION ZERO-COPY) ====="
$RemoteDir/bin/raw_pipe_cli \
  --bench-tile $RemoteDir/data/pmrid_input_night_u16.raw \
  --model $RemoteDir/model/pmrid_hp3_eld_v1_w8a16_v75.bin \
  --iters 63 \
  --out-tile $RemoteDir/out/tile_out_ion.raw 2>&1

echo ""
echo "===== [2/4] TILE BENCH 63x (RAW_REUSED) ====="
$RemoteDir/bin/raw_pipe_cli \
  --bench-tile $RemoteDir/data/pmrid_input_night_u16.raw \
  --model $RemoteDir/model/pmrid_hp3_eld_v1_w8a16_v75.bin \
  --iters 63 --no-ion \
  --out-tile $RemoteDir/out/tile_out_raw.raw 2>&1

echo ""
echo "===== [3/4] STAGE-2 12MP DENOISE (full-ai, night_merged.dng) ====="
$RemoteDir/bin/raw_pipe_cli \
  --input-dng $RemoteDir/data/night_merged.dng \
  --iso 1497 --n-eff 6.51 \
  --profile $RemoteDir/model/hp3_eld_noise_profile_1.0x.json \
  --model $RemoteDir/model/pmrid_hp3_eld_v1_w8a16_v75.bin \
  --full-ai \
  --out $RemoteDir/out/stage2_full_ai.dng 2>&1

echo ""
echo "===== [4/4] E2E 8-FRAME BURST (Adreno OpenCL HDR+ + Hexagon HTP v75) ====="
$RemoteDir/bin/raw_pipe_cli \
  --burst-dir $RemoteDir/data/burst \
  --profile $RemoteDir/model/hp3_eld_noise_profile_1.0x.json \
  --model $RemoteDir/model/pmrid_hp3_eld_v1_w8a16_v75.bin \
  --save-merged $RemoteDir/out/e2e_merged.dng \
  --out $RemoteDir/out/e2e_adapt.dng 2>&1

echo ""
echo "===== THERMAL AFTER ====="
read_temps
"@ -replace "`r", ""

Write-Host "Running raw_pipe_cli suite as non-root shell (uid=2000)..."
$DeviceLog = $RunSh | adb shell "sh" 2>&1 | Out-String
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $OutDir "phase2c_device_$Stamp.txt"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($LogFile, ($DeviceLog -replace "`r`n", "`n"), $Utf8NoBom)
Write-Host $DeviceLog

# Pull outputs for parity check (adb writes transfer stats to stderr)
$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
foreach ($f in @("tile_out_ion.raw", "tile_out_raw.raw", "stage2_full_ai.dng", "e2e_merged.dng", "e2e_adapt.dng")) {
  & adb pull "$RemoteDir/out/$f" (Join-Path $OutDir $f) 2>&1 | Out-Host
}
$ErrorActionPreference = $PrevEap

# Python parity check
& $PythonExe -c "
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r'$RepoRoot\research\src')
from raw_io import load_dng_frame

out = Path(r'$OutDir')
def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.99 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)

# Tile ION vs RAW parity (+ Phase 2B qnn-net-run)
ti = np.fromfile(out / 'tile_out_ion.raw', dtype=np.uint16)
tr = np.fromfile(out / 'tile_out_raw.raw', dtype=np.uint16)
print(f'[PARITY] Tile ION vs RAW: max_abs_lsb={int(np.max(np.abs(ti.astype(int)-tr.astype(int))))}')
p2b = Path(r'$RepoRoot\local_data\outputs\qnn_device_verify\shell\Result_0\output_rggb.raw')
if p2b.exists():
    ref_k = np.fromfile(p2b, dtype=np.float32)
    ti_k = (ti.astype(np.float32) - 20.0) * 0.05812365189194679
    dk = np.abs(ti_k - ref_k)
    print(f'[PARITY] Tile C++ ION vs Phase2B qnn-net-run: max_diff_k={float(dk.max()):.6f} mean_diff_k={float(dk.mean()):.6f}')

# Stage-2 12MP vs PC
s2, _ = load_dng_frame(out / 'stage2_full_ai.dng')
pc_full, _ = load_dng_frame(Path(r'$PcFullDng'))
print(f'[PARITY] Stage-2 12MP vs PC full: PSNR={psnr(s2, pc_full):.2f} dB MAE_DN={float(np.mean(np.abs(s2-pc_full))*959):.4f}')

# E2E merged vs PC HDR+
em, _ = load_dng_frame(out / 'e2e_merged.dng')
pc_m, _ = load_dng_frame(Path(r'$MergedDng'))
print(f'[PARITY] E2E OpenCL HDR+ vs PC HDR+: PSNR={psnr(em, pc_m):.2f} dB MAE_DN={float(np.mean(np.abs(em-pc_m))*959):.4f}')

# E2E adapt vs PC adapt
ea, _ = load_dng_frame(out / 'e2e_adapt.dng')
pc_a, _ = load_dng_frame(Path(r'$PcAdaptDng'))
print(f'[PARITY] E2E adapt vs PC adapt: PSNR={psnr(ea, pc_a):.2f} dB MAE_DN={float(np.mean(np.abs(ea-pc_a))*959):.4f}')
"

if ($Clean) {
  adb shell "rm -rf $RemoteDir"
}
Write-Host "[SAVED] $LogFile"
