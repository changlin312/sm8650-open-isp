# ==============================================================================
# sm8650-open-isp — JDD-HP3-v1 W8A16 HTP v75 Isolated Device Benchmark
# Runs ONLY inside /data/local/tmp/sm8650_open_isp/jdd_bench/
# Does NOT touch /vendor, /system, /data/adb/modules, or DCIM.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe",
  [string]$ModelName = "jdd_hp3_v1",
  [string]$BinPath = "",
  [string]$InfoJson = "",
  [string]$TestDir = "",
  [string]$DeviceVerifySubdir = "qnn_device_verify_jdd_v1",
  [switch]$Clean
)

$ErrorActionPreference = "Continue"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
if (-not $TestDir) {
  $TestDir = Join-Path $RepoRoot "local_data\qnn_calib\jdd_hp3_v1\test"
}
if (-not $InfoJson) {
  $InfoJson = Join-Path $OutDir "${ModelName}_v75_info.json"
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
$LogFile = Join-Path $OutDir "jdd_${ModelName}_bench_$Stamp.txt"
$RemoteDir = "/data/local/tmp/sm8650_open_isp/jdd_bench"
$RemoteBinName = "${ModelName}_w8a16_v75.bin"

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  Write-Error "No authorized ADB device connected."
  exit 1
}

# 1. Generate native uint16 [1, 4, 256, 256] input raw using scale/offset from InfoJson
$InputU16Raw = Join-Path $OutDir "${ModelName}_input_night_u16.raw"
$ListDir = Join-Path $OutDir "jdd_lists"
New-Item -ItemType Directory -Path $ListDir -Force | Out-Null

$nightF32 = Join-Path $TestDir "test_night.raw"
& $PythonExe -c "
import json, numpy as np
info = json.load(open(r'$InfoJson', 'r', encoding='utf-8'))
g = info['info']['graphs'][0]['info']
inp = g['graphInputs'][0]['info']
q = inp['quantizeParams']['scaleOffset']
scale = float(q['scale'])
offset = float(q['offset'])
x = np.fromfile(r'$nightF32', dtype=np.float32)
assert x.size == 1 * 4 * 256 * 256, f'Unexpected size {x.size}'
u16 = np.clip(np.round(x / scale - offset), 0, 65535).astype(np.uint16)
u16.tofile(r'$InputU16Raw')
print(f'NATIVE_U16: size={u16.size} bytes={u16.nbytes} scale={scale} offset={offset} min/max={int(u16.min())}/{int(u16.max())}')
"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
$realScenes = @("night", "isz21", "indoor", "backlit")
$realLines = $realScenes | ForEach-Object { "$RemoteDir/model/test_$_.raw" }
[System.IO.File]::WriteAllText((Join-Path $ListDir "list_real4_f32.txt"), (($realLines -join "`n") + "`n"), $Utf8NoBom)

foreach ($n in @(1, 16, 63)) {
  $listPath = Join-Path $ListDir "list_u16_$n.txt"
  $lines = 1..$n | ForEach-Object { "$RemoteDir/model/${ModelName}_input_night_u16.raw" }
  [System.IO.File]::WriteAllText($listPath, (($lines -join "`n") + "`n"), $Utf8NoBom)
}

# 2. Push isolated QNN runtime & model assets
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
  @($InputU16Raw, "$RemoteDir/model/${ModelName}_input_night_u16.raw"),
  @((Join-Path $TestDir "test_night.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_isz21.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_indoor.raw"), "$RemoteDir/model/"),
  @((Join-Path $TestDir "test_backlit.raw"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_real4_f32.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_1.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_16.txt"), "$RemoteDir/model/"),
  @((Join-Path $ListDir "list_u16_63.txt"), "$RemoteDir/model/")
)

foreach ($pair in $PushPairs) {
  Write-Host "Pushing $(Split-Path -Leaf $pair[0])..."
  adb push $pair[0] $pair[1] | Out-Null
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

adb shell "chmod 755 $RemoteDir/bin/qnn-net-run $RemoteDir/bin/qnn-profile-viewer && chmod -R a+rX $RemoteDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BenchScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
cd $RemoteDir

echo "=== JDD HTP v75 Benchmark: $ModelName ==="
echo "=== 1. Steady-state 16 tiles (native u16, basic profile) ==="
t0=`$(date +%s%3N)
./bin/qnn-net-run \
  --retrieve_context ./model/$RemoteBinName \
  --backend ./lib/libQnnHtp.so \
  --config_file ./model/htp_pmrid_runtime_config.json \
  --input_list ./model/list_u16_16.txt \
  --input_data_type native \
  --output_dir ./out_u16_16 \
  --profiling_level basic
rc=`$?
t1=`$(date +%s%3N)
echo "RC=`$rc WALL_MS=`$((t1-t0))"
if [ -f ./out_u16_16/qnn-profiling-data_0.log ]; then
  ./bin/qnn-profile-viewer \
    --input_log ./out_u16_16/qnn-profiling-data_0.log \
    --reader ./lib/libQnnHtpProfilingReader.so \
    --output_csv ./out_u16_16/prof.csv
  grep -E "NetRun|Execute|Accelerator|Wait|Init" ./out_u16_16/prof.csv | head -n 40
fi

echo "=== 2. 63 tiles (12MP native u16) ==="
t0=`$(date +%s%3N)
./bin/qnn-net-run \
  --retrieve_context ./model/$RemoteBinName \
  --backend ./lib/libQnnHtp.so \
  --config_file ./model/htp_pmrid_runtime_config.json \
  --input_list ./model/list_u16_63.txt \
  --input_data_type native \
  --output_dir ./out_u16_63
rc=`$?
t1=`$(date +%s%3N)
echo "RC=`$rc WALL_MS=`$((t1-t0))"

echo "=== 3. Real 4 scenes FP32 I/O (Root) ==="
./bin/qnn-net-run \
  --retrieve_context ./model/$RemoteBinName \
  --backend ./lib/libQnnHtp.so \
  --config_file ./model/htp_pmrid_runtime_config.json \
  --input_list ./model/list_real4_f32.txt \
  --output_dir ./out_real4
echo "RC=`$?"
"@ -replace "`r`n", "`n"

$LocalSh = Join-Path $OutDir "run_jdd_remote.sh"
[System.IO.File]::WriteAllText($LocalSh, $BenchScript, $Utf8NoBom)
adb push $LocalSh "$RemoteDir/run_jdd_remote.sh" | Out-Null
adb shell "chmod 755 $RemoteDir/run_jdd_remote.sh"

Write-Host "Running Root benchmark on SM8650..."
$RootOut = adb shell "su -c 'sh $RemoteDir/run_jdd_remote.sh'"
$RootOut | Tee-Object -FilePath $LogFile

Write-Host "Running Non-Root shell (uid=2000) real4 parity check..."
$ShellCmd = "export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64; export ADSP_LIBRARY_PATH='$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp'; export CDSP_LIBRARY_PATH='$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp'; cd $RemoteDir; ./bin/qnn-net-run --retrieve_context ./model/$RemoteBinName --backend ./lib/libQnnHtp.so --config_file ./model/htp_pmrid_runtime_config.json --input_list ./model/list_real4_f32.txt --output_dir ./out_shell_real4; echo SHELL_RC=`$?"
$ShellOut = adb shell $ShellCmd
$ShellOut | Tee-Object -FilePath $LogFile -Append

Write-Host "Pulling outputs for parity verification..."
foreach ($i in 0..3) {
  $rDst = Join-Path $DeviceVerifyDir "root\Result_$i"
  $sDst = Join-Path $DeviceVerifyDir "shell\Result_$i"
  New-Item -ItemType Directory -Path $rDst -Force | Out-Null
  New-Item -ItemType Directory -Path $sDst -Force | Out-Null
  adb pull "$RemoteDir/out_real4/Result_$i/output_rgb.raw" $rDst | Out-Null
  adb pull "$RemoteDir/out_shell_real4/Result_$i/output_rgb.raw" $sDst | Out-Null
}
if (Test-Path (Join-Path $OutDir "jdd_prof.csv")) { Remove-Item (Join-Path $OutDir "jdd_prof.csv") }
adb pull "$RemoteDir/out_u16_16/prof.csv" (Join-Path $OutDir "jdd_prof.csv") | Out-Null

if ($Clean) {
  adb shell "su -c 'rm -rf $RemoteDir'"
}
Write-Host "Log saved to: $LogFile"
