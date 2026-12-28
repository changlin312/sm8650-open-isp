# ==============================================================================
# sm8650-open-isp — Convert, W8A16-Quantize, & Compile JDD-HP3-v1
# ONNX (FP32) [1,4,256,256]->[1,3,512,512] -> FP32 DLC -> W8A16 DLC -> HTP v75 .bin
# Strictly obeys AGENTS.md: NEVER full-INT8 RAW activations (uses W8A16).
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-qairt\python.exe",
  [string]$ModelName = "jdd_hp3_v1",
  [string]$OnnxPath = "",
  [string]$CalibList = "",
  [string]$OutDir = "",
  [string]$ActCalib = "min-max",
  [string]$ParamCalib = "min-max",
  [string]$ActSchema = "",
  [string]$PercentileValue = "",
  [string]$InputFp32Dlc = "",
  [switch]$SkipConverter
)

$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")

if (-not $OnnxPath) {
  $OnnxPath = Join-Path $RepoRoot "local_data\checkpoints\jdd_hp3_v1\${ModelName}_256.onnx"
}
if (-not $CalibList) {
  $CalibList = Join-Path $RepoRoot "local_data\qnn_calib\pmrid_hp3_v2\calib_list.txt"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "local_data\qnn_binaries"
}
$InfoOutDir = Join-Path $RepoRoot "local_data\outputs"

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
New-Item -ItemType Directory -Path $InfoOutDir -Force | Out-Null

$Fp32Dlc = if ($InputFp32Dlc) { $InputFp32Dlc } else { Join-Path $OutDir "${ModelName}_fp32.dlc" }
$W8a16Dlc = Join-Path $OutDir "${ModelName}_w8a16.dlc"
$BinName = "${ModelName}_w8a16_v75"
$BinPath = Join-Path $OutDir "$BinName.bin"
$InfoJson = Join-Path $InfoOutDir "${ModelName}_v75_info.json"

$env:QNN_SDK_ROOT = $SdkRoot
$env:QAIRT_SDK_ROOT = $SdkRoot
$env:PYTHONPATH = "$SdkRoot\lib\python"
$env:PATH = "$SdkRoot\bin\x86_64-windows-msvc;$SdkRoot\lib\x86_64-windows-msvc;$env:PATH"

$QairtConverter = "$SdkRoot\bin\x86_64-windows-msvc\qairt-converter"
$QairtQuantizer = "$SdkRoot\bin\x86_64-windows-msvc\qairt-quantizer"
$QairtDlcInfo = "$SdkRoot\bin\x86_64-windows-msvc\qairt-dlc-info"

if (-not $SkipConverter) {
  Write-Host "=== 1. qairt-converter: ONNX -> FP32 DLC ==="
  & $PythonExe $QairtConverter `
    --input_network $OnnxPath `
    --source_model_input_shape input_rggb 1,4,256,256 `
    --source_model_input_layout input_rggb NCHW `
    --output_path $Fp32Dlc
  if ($LASTEXITCODE -ne 0) { throw "qairt-converter failed ($LASTEXITCODE)" }

  Write-Host ""
  Write-Host "=== 1b. Inspect FP32 DLC ==="
  $fp32InfoTxt = Join-Path $InfoOutDir "${ModelName}_fp32_dlc_info.txt"
  & $PythonExe $QairtDlcInfo -i $Fp32Dlc > $fp32InfoTxt
  if ($LASTEXITCODE -ne 0) { throw "qairt-dlc-info (fp32) failed ($LASTEXITCODE)" }
  Get-Content $fp32InfoTxt -TotalCount 20
  Get-Content $fp32InfoTxt | Select-Object -Last 15
} else {
  Write-Host "=== 1. Skipping qairt-converter, reusing $Fp32Dlc ==="
}

Write-Host ""
Write-Host "=== 2. qairt-quantizer: FP32 DLC -> W8A16 DLC (act=$ActCalib, param=$ParamCalib, pct=$PercentileValue) ==="
$qArgs = @(
  $QairtQuantizer,
  "--input_dlc", $Fp32Dlc,
  "--output_dlc", $W8a16Dlc,
  "--input_list", $CalibList,
  "--act_bitwidth", "16",
  "--bias_bitwidth", "32",
  "--use_per_channel_quantization",
  "--act_quantizer_calibration", $ActCalib,
  "--param_quantizer_calibration", $ParamCalib
)
if ($ActSchema) {
  $qArgs += @("--act_quantizer_schema", $ActSchema)
}
if ($PercentileValue) {
  $qArgs += @("--percentile_calibration_value", $PercentileValue)
}
& $PythonExe @qArgs
if ($LASTEXITCODE -ne 0) { throw "qairt-quantizer failed ($LASTEXITCODE)" }

Write-Host ""
Write-Host "=== 2b. Inspect W8A16 DLC ==="
$w8a16InfoTxt = Join-Path $InfoOutDir "${ModelName}_w8a16_dlc_info.txt"
& $PythonExe $QairtDlcInfo -i $W8a16Dlc > $w8a16InfoTxt
if ($LASTEXITCODE -ne 0) { throw "qairt-dlc-info (w8a16) failed ($LASTEXITCODE)" }
Get-Content $w8a16InfoTxt -TotalCount 30
Get-Content $w8a16InfoTxt | Select-Object -Last 20

Write-Host ""
Write-Host "=== 3. qnn-context-binary-generator: W8A16 DLC -> SM8650 HTP v75 .bin ==="
$TmpExtJson = Join-Path $InfoOutDir "${ModelName}_htp_ext.json"
$TmpCfgJson = Join-Path $InfoOutDir "${ModelName}_htp_compile.json"
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
$ExtJsonStr = @"
{
  "graphs": [
    {
      "graph_names": ["${ModelName}_fp32"],
      "vtcm_mb": 8,
      "O": 3
    }
  ],
  "devices": [
    {
      "soc_id": 57,
      "dsp_arch": "v75",
      "cores": [
        {
          "perf_profile": "burst"
        }
      ]
    }
  ]
}
"@
[System.IO.File]::WriteAllText($TmpExtJson, $ExtJsonStr, $Utf8NoBom)

$ExtFwd = $TmpExtJson -replace "\\", "/"
$CfgJsonStr = @"
{
  "backend_extensions": {
    "shared_library_path": "QnnHtpNetRunExtensions.dll",
    "config_file_path": "$ExtFwd"
  }
}
"@
[System.IO.File]::WriteAllText($TmpCfgJson, $CfgJsonStr, $Utf8NoBom)

Push-Location $ScriptDir
try {
  & "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-generator.exe" `
    --backend "$SdkRoot\lib\x86_64-windows-msvc\QnnHtp.dll" `
    --dlc_path $W8a16Dlc `
    --output_dir $OutDir `
    --binary_file $BinName `
    --config_file $TmpCfgJson
  if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-generator failed ($LASTEXITCODE)" }
} finally {
  Pop-Location
}

Write-Host ""
Write-Host "=== 4. qnn-context-binary-utility: Dump HTP v75 Metadata ==="
& "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-utility.exe" `
  --context_binary $BinPath `
  --json_file $InfoJson
if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-utility failed ($LASTEXITCODE)" }

Write-Host ""
if (-not $SkipConverter) {
  Write-Host ("ONNX size      : {0:N0} bytes" -f (Get-Item $OnnxPath).Length)
}
Write-Host ("FP32 DLC size  : {0:N0} bytes" -f (Get-Item $Fp32Dlc).Length)
Write-Host ("W8A16 DLC size : {0:N0} bytes" -f (Get-Item $W8a16Dlc).Length)
Write-Host ("HTP v75 BIN    : {0:N0} bytes" -f (Get-Item $BinPath).Length)
Write-Host "Info JSON      : $InfoJson"
