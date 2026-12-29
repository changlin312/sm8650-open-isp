# ==============================================================================
# sm8650-open-isp — VideoDenoiseNetV1 HTP v75 Isolated Device Benchmark
# Runs ONLY inside /data/local/tmp/sm8650_open_isp/video_denoise_bench/
# Does NOT touch /vendor, /system, /data/adb/modules, or DCIM.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe",
  [string]$ModelName = "video_denoise_v1_c16",
  [string[]]$Modes = @("w8a8", "w8a16"),
  [string]$CalibDir = "",
  [int]$NumFrames = 30,
  [switch]$SkipPushRuntime,
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
$BinDir = Join-Path $RepoRoot "local_data\qnn_binaries"
if (-not $CalibDir) {
  $CalibDir = Join-Path $RepoRoot "local_data\qnn_calib\video_denoise_v1"
}
$ListDir = Join-Path $OutDir "video_denoise_lists"
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
New-Item -ItemType Directory -Path $ListDir -Force | Out-Null

$RemoteDir = "/data/local/tmp/sm8650_open_isp/video_denoise_bench"
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  throw "No authorized ADB device connected."
}

# Prepare remote directories & push QNN runtime once
adb shell "mkdir -p $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp $RemoteDir/model" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Failed to create remote directories" }

if (-not $SkipPushRuntime) {
  $RuntimePairs = @(
    @("$SdkRoot\bin\aarch64-android\qnn-net-run", "$RemoteDir/bin/"),
    @("$SdkRoot\bin\aarch64-android\qnn-profile-viewer", "$RemoteDir/bin/"),
    @("$SdkRoot\lib\aarch64-android\libQnnHtp.so", "$RemoteDir/lib/"),
    @("$SdkRoot\lib\aarch64-android\libQnnHtpV75Stub.so", "$RemoteDir/lib/"),
    @("$SdkRoot\lib\aarch64-android\libQnnHtpNetRunExtensions.so", "$RemoteDir/lib/"),
    @("$SdkRoot\lib\aarch64-android\libQnnSystem.so", "$RemoteDir/lib/"),
    @("$SdkRoot\lib\aarch64-android\libQnnHtpProfilingReader.so", "$RemoteDir/lib/"),
    @("$SdkRoot\lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so", "$RemoteDir/dsp/")
  )
  foreach ($pair in $RuntimePairs) {
    Write-Host "Pushing $(Split-Path -Leaf $pair[0])..."
    adb push $pair[0] $pair[1] | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "adb push failed for $($pair[0])" }
  }
}

# Dedicated runtime config JSON pointing to video_denoise_bench/model/
$RtExtLocal = Join-Path $ListDir "htp_video_runtime_ext.json"
$RtCfgLocal = Join-Path $ListDir "htp_video_runtime_config.json"
$RtExtStr = @'
{
  "devices": [
    {
      "dsp_arch": "v75",
      "cores": [
        {
          "perf_profile": "burst",
          "rpc_control_latency": 100
        }
      ]
    }
  ]
}
'@ -replace "`r`n", "`n"
$RtCfgStr = @"
{
  "backend_extensions": {
    "shared_library_path": "libQnnHtpNetRunExtensions.so",
    "config_file_path": "$RemoteDir/model/htp_video_runtime_ext.json"
  }
}
"@ -replace "`r`n", "`n"
[System.IO.File]::WriteAllText($RtExtLocal, $RtExtStr, $Utf8NoBom)
[System.IO.File]::WriteAllText($RtCfgLocal, $RtCfgStr, $Utf8NoBom)
adb push $RtExtLocal "$RemoteDir/model/" | Out-Null
adb push $RtCfgLocal "$RemoteDir/model/" | Out-Null

$currF32 = Join-Path $CalibDir "calib_curr_0.raw"
$prevF32 = Join-Path $CalibDir "calib_prev_0.raw"

$SummaryRows = @()

$Modes = @($Modes | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($Mode in $Modes) {
  $BinName = "${ModelName}_${Mode}_v75.bin"
  $BinPath = Join-Path $BinDir $BinName
  $InfoJson = Join-Path $OutDir "${ModelName}_${Mode}_v75_info.json"
  if (-not (Test-Path $BinPath)) { throw "Missing context binary: $BinPath" }
  if (-not (Test-Path $InfoJson)) { throw "Missing info json: $InfoJson" }

  Write-Host ""
  Write-Host "=== Benchmarking $ModelName [$Mode] ($NumFrames frames) ==="

  $CurrNative = Join-Path $ListDir "${ModelName}_${Mode}_curr.raw"
  $PrevNative = Join-Path $ListDir "${ModelName}_${Mode}_prev.raw"

  # Generate native quantized inputs using scale/offset/dataType from InfoJson
  & $PythonExe -c "
import json, numpy as np
info = json.load(open(r'$InfoJson', 'r', encoding='utf-8'))
g = info['info']['graphs'][0]['info']
ins = {t['info']['name']: t['info'] for t in g['graphInputs']}
for name, src_path, dst_path in [('input_curr', r'$currF32', r'$CurrNative'), ('input_prev', r'$prevF32', r'$PrevNative')]:
    t = ins[name]
    dt_str = t['dataType']
    dims = t['dimensions']
    q = t['quantizeParams']['scaleOffset']
    scale = float(q['scale'])
    offset = float(q['offset'])
    x = np.fromfile(src_path, dtype=np.float32)
    if '8' in dt_str:
        qarr = np.clip(np.round(x / scale - offset), 0, 255).astype(np.uint8)
    elif '16' in dt_str:
        qarr = np.clip(np.round(x / scale - offset), 0, 65535).astype(np.uint16)
    else:
        raise ValueError(f'Unsupported native dtype: {dt_str}')
    qarr.tofile(dst_path)
    print(f'NATIVE {name}: dtype={dt_str} dims={dims} elems={qarr.size} bytes={qarr.nbytes} scale={scale:.6g} offset={offset}')
"
  if ($LASTEXITCODE -ne 0) { throw "Failed generating native inputs for $Mode" }

  $ListLocal = Join-Path $ListDir "list_${ModelName}_${Mode}_${NumFrames}.txt"
  $line = "input_curr:=$RemoteDir/model/${ModelName}_${Mode}_curr.raw input_prev:=$RemoteDir/model/${ModelName}_${Mode}_prev.raw"
  $lines = 1..$NumFrames | ForEach-Object { $line }
  [System.IO.File]::WriteAllText($ListLocal, (($lines -join "`n") + "`n"), $Utf8NoBom)

  adb push $BinPath "$RemoteDir/model/$BinName" | Out-Null
  adb push $CurrNative "$RemoteDir/model/${ModelName}_${Mode}_curr.raw" | Out-Null
  adb push $PrevNative "$RemoteDir/model/${ModelName}_${Mode}_prev.raw" | Out-Null
  adb push $ListLocal "$RemoteDir/model/list_${ModelName}_${Mode}.txt" | Out-Null
  adb shell "chmod 755 $RemoteDir/bin/qnn-net-run $RemoteDir/bin/qnn-profile-viewer && chmod -R a+rX $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp $RemoteDir/model" | Out-Null

  $RemoteOut = "$RemoteDir/out_${ModelName}_${Mode}"
  $RemoteSh = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
rm -rf $RemoteOut
cd $RemoteDir
t0=`$(date +%s%3N)
./bin/qnn-net-run \
  --retrieve_context ./model/$BinName \
  --backend ./lib/libQnnHtp.so \
  --config_file ./model/htp_video_runtime_config.json \
  --input_list ./model/list_${ModelName}_${Mode}.txt \
  --input_data_type native \
  --output_dir $RemoteOut \
  --profiling_level basic
rc=`$?
t1=`$(date +%s%3N)
echo "BENCH_RC=`$rc WALL_MS=`$((t1-t0))"
if [ -f $RemoteOut/qnn-profiling-data_0.log ]; then
  ./bin/qnn-profile-viewer \
    --input_log $RemoteOut/qnn-profiling-data_0.log \
    --reader ./lib/libQnnHtpProfilingReader.so \
    --output_csv $RemoteOut/prof.csv
fi
"@ -replace "`r`n", "`n"

  $LocalSh = Join-Path $ListDir "run_${ModelName}_${Mode}.sh"
  [System.IO.File]::WriteAllText($LocalSh, $RemoteSh, $Utf8NoBom)
  adb push $LocalSh "$RemoteDir/run_${ModelName}_${Mode}.sh" | Out-Null
  adb shell "chmod 755 $RemoteDir/run_${ModelName}_${Mode}.sh" | Out-Null

  $RunOut = adb shell "su -c 'sh $RemoteDir/run_${ModelName}_${Mode}.sh'"
  $LocalLog = Join-Path $OutDir "prof_${ModelName}_${Mode}.txt"
  [System.IO.File]::WriteAllText($LocalLog, ($RunOut -join "`n") + "`n", $Utf8NoBom)
  $RunOut | Select-String -Pattern "BENCH_RC=|QNN_LOG_LEVEL|Init Stat|Execute Stat|error" | Select-Object -First 8 | Write-Host

  $Parsed = & $PythonExe -c "
import json, os, re
info = json.load(open(r'$InfoJson', 'r', encoding='utf-8'))
g = info['info']['graphs'][0]['info']
io_bytes = 0
for t in g['graphInputs'] + g['graphOutputs']:
    dt = t['info']['dataType']
    bpe = 1 if '8' in dt else (2 if '16' in dt else 4)
    n = 1
    for d in t['info']['dimensions']: n *= d
    io_bytes += n * bpe
bin_bytes = os.path.getsize(r'$BinPath')
spill_bytes = info['info'].get('spillFillBufferSize', 0)

seg = open(r'$LocalLog', 'r', encoding='utf-8', errors='ignore').read()
def avg_ms(pat):
    vals = [int(x) for x in re.findall(pat + r'\s*:\s*(\d+)\s*us', seg, flags=re.M)]
    if not vals: return -1.0, 0
    sub = vals[1:] if len(vals) > 3 else vals
    return (sum(sub) / len(sub)) / 1000.0, len(vals)

accel_ms, n_accel = avg_ms(r'^Accelerator \(execute\) time')
accel_nw_ms, _ = avg_ms(r'^Accelerator \(execute excluding wait\) time')
qnn_acc_ms, _ = avg_ms(r'^QNN accelerator \(execute\) time')
rpc_ms, n_rpc = avg_ms(r'^RPC \(execute\) time')
qnn_ms, _ = avg_ms(r'^QNN \(execute\) time')
m_wall = re.search(r'WALL_MS=(\d+)', seg)
wall_ms = int(m_wall.group(1)) if m_wall else -1

print(json.dumps({
    'model': '$ModelName',
    'mode': '$Mode',
    'bin_mb': round(bin_bytes / (1024*1024), 2),
    'io_mb': round(io_bytes / (1024*1024), 2),
    'spill_mb': round(spill_bytes / (1024*1024), 2),
    'htp_nw_ms': round(accel_nw_ms, 3),
    'htp_accel_ms': round(accel_ms, 3),
    'qnn_acc_ms': round(qnn_acc_ms, 3),
    'rpc_exec_ms': round(rpc_ms, 3),
    'qnn_exec_ms': round(qnn_ms, 3),
    'wall_ms': wall_ms,
    'n_frames': n_accel,
}))
"
  Write-Host "RESULT: $Parsed"
  $SummaryRows += ($Parsed | ConvertFrom-Json)
}

Write-Host ""
Write-Host "=== Summary Table ($ModelName) ==="
$SummaryRows | Format-Table -AutoSize

if ($Clean) {
  adb shell "su -c 'rm -rf $RemoteDir'" | Out-Null
}
