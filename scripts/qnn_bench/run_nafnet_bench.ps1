# ==============================================================================
# sm8650-open-isp Phase 0.2 — NAFNet-DeNoise W8A16 qnn-net-run Benchmark
# Runs ONLY inside /data/local/tmp/sm8650_open_isp/nafnet_bench/
# Does NOT touch /vendor, /system, /data/adb/modules, or DCIM.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$BinPath = "",
  [switch]$Clean
)

$ErrorActionPreference = "Continue"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

if (-not $BinPath) {
  $BinPath = Join-Path $RepoRoot "local_data\qnn_binaries\nafnet_denoise_w8a16_v75.bin"
}
if (-not (Test-Path $BinPath)) {
  Write-Error "Context binary not found: $BinPath"
  exit 1
}

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $OutDir "phase0_nafnet_bench_$Stamp.txt"
$RemoteDir = "/data/local/tmp/sm8650_open_isp/nafnet_bench"

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  Write-Error "No authorized ADB device connected."
  exit 1
}

# 1. Generate realistic synthetic NHWC [1, 256, 256, 3] UINT16 input raw (393,216 bytes)
$InputRaw = Join-Path $OutDir "input_256x256_u16.raw"
$ListDir = Join-Path $OutDir "nafnet_lists"
New-Item -ItemType Directory -Path $ListDir -Force | Out-Null

python -c "
import numpy as np
rng = np.random.default_rng(42)
h, w, c = 256, 256, 3
yy, xx = np.meshgrid(np.linspace(0.05, 0.90, h), np.linspace(0.05, 0.90, w), indexing='ij')
img = np.stack([xx, yy, 0.5*(xx+yy)], axis=-1)
img = np.clip(img + rng.normal(0.0, 0.04, img.shape), 0.0, 1.0)
u16 = (img * 65535.0).astype(np.uint16)
u16.tofile(r'$InputRaw')
print('INPUT_SHAPE:', u16.shape, 'DTYPE:', u16.dtype, 'BYTES:', u16.nbytes)
"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
foreach ($n in @(1, 24, 96, 192)) {
  $listPath = Join-Path $ListDir "list_$n.txt"
  $lines = 1..$n | ForEach-Object { "$RemoteDir/model/input_256x256_u16.raw" }
  [System.IO.File]::WriteAllText($listPath, (($lines -join "`n") + "`n"), $Utf8NoBom)
}

# 2. Push isolated runtime & model assets
Write-Host "Preparing remote dir: $RemoteDir"
adb shell "rm -rf $RemoteDir/out_* && mkdir -p $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp $RemoteDir/model"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$PushPairs = @(
  @("$SdkRoot\bin\aarch64-android\qnn-net-run", "$RemoteDir/bin/"),
  @("$SdkRoot\bin\aarch64-android\qnn-profile-viewer", "$RemoteDir/bin/"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtp.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtpV75Stub.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtpNetRunExtensions.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnSystem.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\aarch64-android\libQnnHtpProfilingReader.so", "$RemoteDir/lib/"),
  @("$SdkRoot\lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so", "$RemoteDir/dsp/"),
  @($BinPath, "$RemoteDir/model/nafnet_denoise_w8a16_v75.bin"),
  @((Join-Path $ScriptDir "htp_sm8650_runtime_config.json"), "$RemoteDir/model/"),
  @((Join-Path $ScriptDir "htp_sm8650_runtime_ext.json"), "$RemoteDir/model/"),
  @($InputRaw, "$RemoteDir/model/input_256x256_u16.raw"),
  @((Join-Path $ListDir "list_1.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_24.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_96.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_192.txt"), "$RemoteDir/model/")
)

foreach ($pair in $PushPairs) {
  Write-Host "Pushing $(Split-Path -Leaf $pair[0])..."
  adb push $pair[0] $pair[1]
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

adb shell "chmod 755 $RemoteDir/bin/qnn-net-run $RemoteDir/bin/qnn-profile-viewer && chmod -R a+rX $RemoteDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BenchScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
cd $RemoteDir

read_temps() {
  for tz in /sys/class/thermal/thermal_zone*; do
    t=`$(cat "`$tz/type" 2>/dev/null)
    v=`$(cat "`$tz/temp" 2>/dev/null)
    case "`$t" in
      *nsp*|*cdsp*|*socd*|*battery*|*skin*|*cpu-0-0*|*gpuss*)
        echo "  `$t: `$v"
        ;;
    esac
  done
}

run_case() {
  LABEL="`$1"
  LIST="`$2"
  OUT="`$3"
  PROF="`$4"
  rm -rf "`$OUT"
  echo ""
  echo "===== CASE: `$LABEL ====="
  T0=`$(date +%s%3N)
  $RemoteDir/bin/qnn-net-run \
    --retrieve_context $RemoteDir/model/nafnet_denoise_w8a16_v75.bin \
    --backend $RemoteDir/lib/libQnnHtp.so \
    --config_file $RemoteDir/model/htp_sm8650_runtime_config.json \
    --input_list "`$LIST" \
    --use_native_input_files \
    --use_native_output_files \
    --profiling_level "`$PROF" \
    --output_dir "`$OUT" 2>&1
  RC=`$?
  T1=`$(date +%s%3N)
  echo "EXIT_CODE=`$RC WALL_MS=`$((T1 - T0))"
  if [ "`$PROF" != "off" ] && [ -f "`$OUT/qnn-profiling-data_0.log" ]; then
    echo "--- qnn-profile-viewer ---"
    $RemoteDir/bin/qnn-profile-viewer \
      --input_log "`$OUT/qnn-profiling-data_0.log" \
      --reader $RemoteDir/lib/libQnnHtpProfilingReader.so 2>&1 | head -n 60
  fi
  ls -la "`$OUT/Result_0/" 2>&1 | head -n 10
}

echo "===== THERMAL BEFORE ====="
read_temps

run_case "1_TILE_BASIC_PROF" "$RemoteDir/model/list_1.txt" "$RemoteDir/out_1" "basic"
run_case "24_TILES_CONTINUOUS" "$RemoteDir/model/list_24.txt" "$RemoteDir/out_24" "basic"
run_case "96_TILES_CONTINUOUS" "$RemoteDir/model/list_96.txt" "$RemoteDir/out_96" "off"
run_case "192_TILES_12MP_EQ" "$RemoteDir/model/list_192.txt" "$RemoteDir/out_192" "off"

echo ""
echo "===== THERMAL AFTER ====="
read_temps
"@ -replace "`r", ""

$ShellCheckScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
cd $RemoteDir
echo "===== NON-ROOT SHELL (uid=2000) 1-TILE CHECK ====="
id
rm -rf $RemoteDir/out_shell_1
$RemoteDir/bin/qnn-net-run \
  --retrieve_context $RemoteDir/model/nafnet_denoise_w8a16_v75.bin \
  --backend $RemoteDir/lib/libQnnHtp.so \
  --config_file $RemoteDir/model/htp_sm8650_runtime_config.json \
  --input_list $RemoteDir/model/list_1.txt \
  --use_native_input_files \
  --use_native_output_files \
  --output_dir $RemoteDir/out_shell_1 2>&1
echo "SHELL_EXIT_CODE=`$?"
ls -la $RemoteDir/out_shell_1/Result_0/ 2>&1
"@ -replace "`r", ""

Write-Host "Running qnn-net-run benchmark as ROOT (su -c sh)..."
$RootOut = $BenchScript | adb shell "su -c sh" 2>&1 | Out-String

Write-Host "Running non-root shell 1-tile check..."
$ShellOut = $ShellCheckScript | adb shell "sh" 2>&1 | Out-String

# 3. Pull one output tensor and sanity check
$OutRawLocal = Join-Path $OutDir "nafnet_out_256x256_u16.raw"
adb pull "$RemoteDir/out_1/Result_0/denoised_image_native.raw" $OutRawLocal 2>&1 | Out-Null
$SanityOut = ""
if (Test-Path $OutRawLocal) {
  $SanityOut = python -c "
import numpy as np
x = np.fromfile(r'$InputRaw', dtype=np.uint16)
y = np.fromfile(r'$OutRawLocal', dtype=np.uint16)
print(f'IN : len={x.size} min={x.min()} max={x.max()} mean={x.mean():.1f} std={x.std():.1f}')
print(f'OUT: len={y.size} min={y.min()} max={y.max()} mean={y.mean():.1f} std={y.std():.1f}')
print(f'NONZERO_FRAC={(y != 0).mean():.4f} UNIQUE={np.unique(y).size}')
" 2>&1 | Out-String
} else {
  $SanityOut = "OUTPUT_FILE_MISSING"
}

$Header = @(
  "===== PHASE 0.2 NAFNET-DENOISE W8A16 HTP v75 BENCHMARK =====",
  "DATE=$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')",
  "SDK_ROOT=$SdkRoot",
  "CONTEXT_BIN=$BinPath",
  ""
) -join "`n"

$Full = $Header + "`n" + $RootOut.TrimEnd() + "`n`n" + $ShellOut.TrimEnd() + "`n`n===== OUTPUT TENSOR SANITY CHECK =====`n" + $SanityOut.TrimEnd() + "`n"
[System.IO.File]::WriteAllText($LogFile, ($Full -replace "`r`n", "`n"), $Utf8NoBom)

if ($Clean) {
  Write-Host "Cleaning $RemoteDir..."
  adb shell "rm -rf $RemoteDir"
}

Write-Host ""
Write-Host "Saved benchmark log: $LogFile"
