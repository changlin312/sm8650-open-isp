# ==============================================================================
# sm8650-open-isp Phase 2B — PMRID_HP3_ELD v1 W8A16 HTP v75 Device Benchmark
# Runs ONLY inside /data/local/tmp/sm8650_open_isp/pmrid_bench/
# Does NOT touch /vendor, /system, /data/adb/modules, or DCIM.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe",
  [string]$ModelName = "pmrid_hp3_eld_v1",
  [string]$BinPath = "",
  [string]$TestDir = "",
  [string]$DeviceVerifySubdir = "qnn_device_verify",
  [switch]$Clean
)

$ErrorActionPreference = "Continue"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
if (-not $TestDir) {
  $TestDir = Join-Path $RepoRoot "local_data\qnn_calib\pmrid_eld_v1\test"
}
$DeviceVerifyDir = Join-Path $OutDir $DeviceVerifySubdir
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $DeviceVerifyDir "root") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $DeviceVerifyDir "shell") -Force | Out-Null

if (-not $BinPath) {
  $BinPath = Join-Path $RepoRoot "local_data\qnn_binaries\${ModelName}_w8a16_v75.bin"
}
if (-not (Test-Path $BinPath)) {
  Write-Error "Context binary not found: $BinPath"
  exit 1
}

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $OutDir "phase2_${ModelName}_bench_$Stamp.txt"
$RemoteDir = "/data/local/tmp/sm8650_open_isp/pmrid_bench"
$RemoteBinName = "${ModelName}_w8a16_v75.bin"

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  Write-Error "No authorized ADB device connected."
  exit 1
}

# 1. Generate realistic native uint16 [1, 4, 256, 256] input raw (524,288 bytes)
#    using exact uFxp_16 scale/offset from pmrid_eld_v1_v75_info.json
$InputU16Raw = Join-Path $OutDir "pmrid_input_night_u16.raw"
$ListDir = Join-Path $OutDir "pmrid_lists"
New-Item -ItemType Directory -Path $ListDir -Force | Out-Null

$nightF32 = Join-Path $TestDir "test_night.raw"
& $PythonExe -c "
import numpy as np
x = np.fromfile(r'$nightF32', dtype=np.float32)
assert x.size == 1 * 4 * 256 * 256, f'Unexpected size {x.size}'
scale = 0.05798729136586189
offset = -16.0
u16 = np.clip(np.round(x / scale - offset), 0, 65535).astype(np.uint16)
u16.tofile(r'$InputU16Raw')
print('NATIVE_U16:', u16.size, 'BYTES:', u16.nbytes, 'MIN/MAX:', int(u16.min()), int(u16.max()))
"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$realScenes = @("night", "isz21", "indoor", "backlit")
$realLines = $realScenes | ForEach-Object { "$RemoteDir/model/test_$_.raw" }
[System.IO.File]::WriteAllText((Join-Path $ListDir "list_real4_f32.txt"), (($realLines -join "`n") + "`n"), $Utf8NoBom)

foreach ($n in @(1, 63, 126)) {
  $listPath = Join-Path $ListDir "list_u16_$n.txt"
  $lines = 1..$n | ForEach-Object { "$RemoteDir/model/pmrid_input_night_u16.raw" }
  [System.IO.File]::WriteAllText($listPath, (($lines -join "`n") + "`n"), $Utf8NoBom)
}

# 2. Push isolated QNN runtime & model assets (only into /data/local/tmp/sm8650_open_isp/pmrid_bench/)
Write-Host "Preparing remote dir: $RemoteDir"
adb shell "su -c 'rm -rf $RemoteDir/out_*' && mkdir -p $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp $RemoteDir/model"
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
  @($BinPath, "$RemoteDir/model/$RemoteBinName"),
  @((Join-Path $ScriptDir "htp_pmrid_runtime_config.json"), "$RemoteDir/model/"),
  @((Join-Path $ScriptDir "htp_pmrid_runtime_ext.json"), "$RemoteDir/model/"),
  @($InputU16Raw, "$RemoteDir/model/pmrid_input_night_u16.raw"),
  @((Join-Path $TestDir "test_night.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_isz21.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_indoor.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_backlit.raw"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_real4_f32.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_1.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_63.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_126.txt"), "$RemoteDir/model/")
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
  NATIVE="`$5"
  rm -rf "`$OUT"
  echo ""
  echo "===== CASE: `$LABEL ====="
  EXTRA=""
  if [ "`$NATIVE" = "yes" ]; then
    EXTRA="--use_native_input_files --use_native_output_files"
  fi
  T0=`$(date +%s%3N)
  $RemoteDir/bin/qnn-net-run \
    --retrieve_context $RemoteDir/model/$RemoteBinName \
    --backend $RemoteDir/lib/libQnnHtp.so \
    --config_file $RemoteDir/model/htp_pmrid_runtime_config.json \
    --input_list "`$LIST" \
    `$EXTRA \
    --profiling_level "`$PROF" \
    --output_dir "`$OUT" 2>&1
  RC=`$?
  T1=`$(date +%s%3N)
  echo "EXIT_CODE=`$RC WALL_MS=`$((T1 - T0))"
  if [ "`$PROF" != "off" ] && [ -f "`$OUT/qnn-profiling-data_0.log" ]; then
    echo "--- qnn-profile-viewer ---"
    $RemoteDir/bin/qnn-profile-viewer \
      --input_log "`$OUT/qnn-profiling-data_0.log" \
      --reader $RemoteDir/lib/libQnnHtpProfilingReader.so 2>&1 | head -n 65
  fi
  ls -la "`$OUT/Result_0/" 2>&1 | head -n 10
}

echo "===== THERMAL BEFORE ====="
read_temps

run_case "4_REAL_TILES_F32_IO" "$RemoteDir/model/list_real4_f32.txt" "$RemoteDir/out_real4" "basic" "no"
run_case "1_TILE_NATIVE_U16_PROF" "$RemoteDir/model/list_u16_1.txt" "$RemoteDir/out_u16_1" "basic" "yes"
run_case "63_TILES_12MP_NATIVE_U16" "$RemoteDir/model/list_u16_63.txt" "$RemoteDir/out_u16_63" "basic" "yes"
run_case "126_TILES_2X12MP_NATIVE_U16" "$RemoteDir/model/list_u16_126.txt" "$RemoteDir/out_u16_126" "off" "yes"

echo ""
echo "===== THERMAL AFTER ====="
read_temps
"@ -replace "`r", ""

$ShellCheckScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
cd $RemoteDir
echo "===== NON-ROOT SHELL (uid=2000) 4-REAL-TILES CHECK ====="
id
rm -rf $RemoteDir/out_shell_real4
T0=`$(date +%s%3N)
$RemoteDir/bin/qnn-net-run \
  --retrieve_context $RemoteDir/model/$RemoteBinName \
  --backend $RemoteDir/lib/libQnnHtp.so \
  --config_file $RemoteDir/model/htp_pmrid_runtime_config.json \
  --input_list $RemoteDir/model/list_real4_f32.txt \
  --output_dir $RemoteDir/out_shell_real4 2>&1
RC=`$?
T1=`$(date +%s%3N)
echo "SHELL_EXIT_CODE=`$RC WALL_MS=`$((T1 - T0))"
ls -la $RemoteDir/out_shell_real4/Result_0/ 2>&1
"@ -replace "`r", ""

Write-Host "Running qnn-net-run benchmark as ROOT (su -c sh)..."
$RootOut = $BenchScript | adb shell "su -c sh" 2>&1 | Out-String

Write-Host "Running non-root shell 4-real-tiles parity check..."
$ShellOut = $ShellCheckScript | adb shell "sh" 2>&1 | Out-String

# 3. Pull back root and non-root shell outputs for accuracy & bit-exact parity verification
Write-Host "Pulling back real-tile float32 outputs for parity check..."
foreach ($i in 0..3) {
  $rDst = Join-Path $DeviceVerifyDir "root\Result_$i"
  $sDst = Join-Path $DeviceVerifyDir "shell\Result_$i"
  New-Item -ItemType Directory -Path $rDst -Force | Out-Null
  New-Item -ItemType Directory -Path $sDst -Force | Out-Null
  adb pull "$RemoteDir/out_real4/Result_$i/output_rggb.raw" (Join-Path $rDst "output_rggb.raw") 2>&1 | Out-Null
  adb pull "$RemoteDir/out_shell_real4/Result_$i/output_rggb.raw" (Join-Path $sDst "output_rggb.raw") 2>&1 | Out-Null
}

$Header = @(
  "===== PHASE 2B $ModelName W8A16 HTP v75 BENCHMARK =====",
  "DATE=$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')",
  "SDK_ROOT=$SdkRoot",
  "CONTEXT_BIN=$BinPath",
  ""
) -join "`n"

$Full = $Header + "`n" + $RootOut.TrimEnd() + "`n`n" + $ShellOut.TrimEnd() + "`n"
[System.IO.File]::WriteAllText($LogFile, ($Full -replace "`r`n", "`n"), $Utf8NoBom)

if ($Clean) {
  Write-Host "Cleaning $RemoteDir..."
  adb shell "rm -rf $RemoteDir"
}

Write-Host ""
Write-Host "Saved benchmark log: $LogFile"
