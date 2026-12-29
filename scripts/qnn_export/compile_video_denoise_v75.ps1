# ==============================================================================
# sm8650-open-isp — Convert, Quantize (W8A8 / Mixed / W8A16), & Compile VideoDenoiseNetV1
# ONNX (FP32) 2x[1,12,540,960] -> FP32 DLC -> Quantized DLC -> SM8650 HTP v75 .bin
# Supports native NHWC I/O (-IoLayout NHWC) to eliminate all boundary Transpose ops.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-qairt\python.exe",
  [string]$ModelName = "video_denoise_v1_c16",
  [string]$OutTag = "",
  [string]$IoLayout = "NCHW",
  [string]$OnnxPath = "",
  [string]$CalibList = "",
  [string]$OutDir = "",
  [int]$Height = 540,
  [int]$Width = 960,
  [string[]]$Modes = @("w8a8", "w8a16"),
  [switch]$LockDeltaZeroPoint,
  [double]$MaxDelta = 0.15
)

$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")

if (-not $OnnxPath) {
  $OnnxPath = Join-Path $RepoRoot "local_data\checkpoints\video_denoise_v1\${ModelName}.onnx"
}
if (-not $CalibList) {
  $CalibList = Join-Path $RepoRoot "local_data\qnn_calib\video_denoise_v1\calib_list.txt"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "local_data\qnn_binaries"
}
$InfoOutDir = Join-Path $RepoRoot "local_data\outputs"

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
New-Item -ItemType Directory -Path $InfoOutDir -Force | Out-Null

$env:QNN_SDK_ROOT = $SdkRoot
$env:QAIRT_SDK_ROOT = $SdkRoot
$env:PYTHONPATH = "$SdkRoot\lib\python"
$env:PATH = "$SdkRoot\bin\x86_64-windows-msvc;$SdkRoot\lib\x86_64-windows-msvc;$env:PATH"

$QairtConverter = "$SdkRoot\bin\x86_64-windows-msvc\qairt-converter"
$QairtQuantizer = "$SdkRoot\bin\x86_64-windows-msvc\qairt-quantizer"
$QairtDlcInfo = "$SdkRoot\bin\x86_64-windows-msvc\qairt-dlc-info"

$TagName = if ($OutTag) { "${ModelName}_${OutTag}" } else { $ModelName }
$Fp32Dlc = Join-Path $OutDir "${TagName}_fp32.dlc"
$ShapeStr = "1,12,${Height},${Width}"
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

function Invoke-Converter([string]$DstDlc, [string]$OverridesJson = "") {
  $cArgs = @(
    $QairtConverter,
    "--input_network", $OnnxPath,
    "--source_model_input_shape", "input_curr", $ShapeStr,
    "--source_model_input_layout", "input_curr", "NCHW",
    "--source_model_input_shape", "input_prev", $ShapeStr,
    "--source_model_input_layout", "input_prev", "NCHW",
    "--output_path", $DstDlc
  )
  if ($IoLayout.ToUpper() -eq "NHWC") {
    $cArgs += @(
      "--desired_input_layout", "input_curr", "NHWC",
      "--desired_input_layout", "input_prev", "NHWC",
      "--source_model_output_layout", "output_curr", "NCHW",
      "--desired_output_layout", "output_curr", "NHWC"
    )
  }
  if ($OverridesJson) {
    $cArgs += @("--quantization_overrides", $OverridesJson)
  }
  & $PythonExe @cArgs
  if ($LASTEXITCODE -ne 0) { throw "qairt-converter failed ($LASTEXITCODE)" }
}

Write-Host "=== 1. qairt-converter: ONNX -> FP32 DLC ($TagName, io=$IoLayout, shape=$ShapeStr) ==="
Invoke-Converter -DstDlc $Fp32Dlc

$fp32InfoTxt = Join-Path $InfoOutDir "${TagName}_fp32_dlc_info.txt"
& $PythonExe $QairtDlcInfo -i $Fp32Dlc > $fp32InfoTxt
if ($LASTEXITCODE -ne 0) { throw "qairt-dlc-info (fp32) failed ($LASTEXITCODE)" }

$TransposeHits = (Get-Content $fp32InfoTxt | Select-String -Pattern "\|\s*Transpose\s*\|")
$TransposeCount = if ($TransposeHits) { $TransposeHits.Count } else { 0 }
Write-Host "Transpose op count in FP32 DLC: $TransposeCount"

$GraphName = $TagName
$GraphLine = Get-Content $fp32InfoTxt | Select-String -Pattern "Graph Name:\s*(\S+)" | Select-Object -First 1
if ($GraphLine) {
  $GraphName = $GraphLine.Matches[0].Groups[1].Value
}
Write-Host "Detected graph name: $GraphName"

$Modes = @($Modes | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($Mode in $Modes) {
  $QuantDlc = Join-Path $OutDir "${TagName}_${Mode}.dlc"
  $BinName = "${TagName}_${Mode}_v75"
  $BinPath = Join-Path $OutDir "$BinName.bin"
  $InfoJson = Join-Path $InfoOutDir "${TagName}_${Mode}_v75_info.json"

  $SrcFp32Dlc = $Fp32Dlc
  $QuantOverrides = ""
  if ($Mode -eq "w8a8") {
    $ActBits = "8"
    if ($LockDeltaZeroPoint) {
      # Pass overrides to qairt-quantizer (NOT qairt-converter!) so ONNX simplification
      # & HTP graph fusion stay 100% enabled (keeps c24_nhwc at ~4.0 ms instead of 15.5 ms).
      $OverridesPath = Join-Path $InfoOutDir "${TagName}_zp128_overrides.json"
      $DScale = $MaxDelta / 127.0
      $DMin = -128.0 * $DScale
      $IoScale = 1.0 / 255.0
      $ActEnc = [ordered]@{
        "input_curr" = @([ordered]@{ bitwidth = 8; dtype = "int"; is_symmetric = "False"; min = 0.0; max = 1.0; offset = 0; scale = $IoScale })
        "input_prev" = @([ordered]@{ bitwidth = 8; dtype = "int"; is_symmetric = "False"; min = 0.0; max = 1.0; offset = 0; scale = $IoScale })
        "output_curr" = @([ordered]@{ bitwidth = 8; dtype = "int"; is_symmetric = "False"; min = $DMin; max = $MaxDelta; offset = -128; scale = $DScale })
      }
      $OvObj = [ordered]@{
        activation_encodings = $ActEnc
        param_encodings = [ordered]@{}
      }
      $OvJson = ($OvObj | ConvertTo-Json -Depth 5) -replace "`r`n", "`n"
      [System.IO.File]::WriteAllText($OverridesPath, $OvJson, $Utf8NoBom)
      $QuantOverrides = $OverridesPath
    }
  } elseif ($Mode -eq "w8a16") {
    $ActBits = "16"
  } elseif ($Mode -eq "mixed") {
    $ActBits = "8"
    $SrcFp32Dlc = Join-Path $OutDir "${TagName}_mixed_fp32.dlc"
    $OverridesPath = Join-Path $InfoOutDir "${TagName}_mixed_overrides.json"
    $MixedTensors = @(
      "input_curr",
      "input_prev",
      "output_curr",
      "/Concat_output_0",
      "/stem/dw/Conv_output_0",
      "/stem/pw/Conv_output_0",
      "/stem/act/Relu_output_0",
      "/alpha_head/Conv_output_0",
      "/alpha_act/Sigmoid_output_0",
      "/Sub_output_0",
      "/Mul_output_0",
      "/Add_output_0",
      "/res_out/dw/Conv_output_0",
      "/res_out/pw/Conv_output_0"
    )
    $ActEnc = [ordered]@{}
    foreach ($t in $MixedTensors) {
      $ActEnc[$t] = @([ordered]@{ bitwidth = 16; dtype = "int" })
    }
    $OvObj = [ordered]@{
      activation_encodings = $ActEnc
      param_encodings = [ordered]@{}
    }
    $OvJson = ($OvObj | ConvertTo-Json -Depth 5) -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($OverridesPath, $OvJson, $Utf8NoBom)
    Write-Host ""
    Write-Host "=== 1b[mixed]. qairt-converter with A16 overrides (I/O + gate + tail) ==="
    Invoke-Converter -DstDlc $SrcFp32Dlc -OverridesJson $OverridesPath
  } else {
    throw "Unknown mode: $Mode"
  }

  Write-Host ""
  Write-Host "=== 2[$Mode]. qairt-quantizer: FP32 DLC -> $Mode DLC (default act=${ActBits}b) ==="
  $qArgs = @(
    $QairtQuantizer,
    "--input_dlc", $SrcFp32Dlc,
    "--output_dlc", $QuantDlc,
    "--input_list", $CalibList,
    "--act_bitwidth", $ActBits,
    "--bias_bitwidth", "32",
    "--use_per_channel_quantization",
    "--act_quantizer_calibration", "min-max",
    "--param_quantizer_calibration", "min-max"
  )
  if ($QuantOverrides) {
    $qArgs += @("--quantization_overrides", $QuantOverrides)
  }
  & $PythonExe @qArgs
  if ($LASTEXITCODE -ne 0) { throw "qairt-quantizer ($Mode) failed ($LASTEXITCODE)" }

  if ($Mode -eq "mixed") {
    $MixedInfoTxt = Join-Path $InfoOutDir "${TagName}_mixed_dlc_info.txt"
    & $PythonExe $QairtDlcInfo -i $QuantDlc > $MixedInfoTxt
    if ($LASTEXITCODE -ne 0) { throw "qairt-dlc-info (mixed) failed ($LASTEXITCODE)" }
    $n16 = (Get-Content $MixedInfoTxt | Select-String -Pattern "uFxp_16").Count
    $n8 = (Get-Content $MixedInfoTxt | Select-String -Pattern "uFxp_8").Count
    Write-Host "Mixed DLC encodings summary: uFxp_16 hits=$n16 | uFxp_8 hits=$n8"
    Get-Content $MixedInfoTxt | Select-String -Pattern "^\| (input_curr|input_prev|output_curr|/Add_output_0|/alpha_act|/e0/pw/Conv|/d0_block/Add|/res_out/pw)" | Select-Object -First 20 | Write-Host
  }

  Write-Host ""
  Write-Host "=== 3[$Mode]. qnn-context-binary-generator: $Mode DLC -> HTP v75 .bin ==="
  $TmpExtJson = Join-Path $InfoOutDir "${TagName}_${Mode}_htp_ext.json"
  $TmpCfgJson = Join-Path $InfoOutDir "${TagName}_${Mode}_htp_compile.json"
  $ExtJsonStr = @"
{
  "graphs": [
    {
      "graph_names": ["$GraphName"],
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
"@ -replace "`r`n", "`n"
  [System.IO.File]::WriteAllText($TmpExtJson, $ExtJsonStr, $Utf8NoBom)

  $ExtFwd = $TmpExtJson -replace "\\", "/"
  $CfgJsonStr = @"
{
  "backend_extensions": {
    "shared_library_path": "QnnHtpNetRunExtensions.dll",
    "config_file_path": "$ExtFwd"
  }
}
"@ -replace "`r`n", "`n"
  [System.IO.File]::WriteAllText($TmpCfgJson, $CfgJsonStr, $Utf8NoBom)

  Push-Location $ScriptDir
  try {
    & "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-generator.exe" `
      --backend "$SdkRoot\lib\x86_64-windows-msvc\QnnHtp.dll" `
      --dlc_path $QuantDlc `
      --output_dir $OutDir `
      --binary_file $BinName `
      --config_file $TmpCfgJson
    if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-generator ($Mode) failed ($LASTEXITCODE)" }
  } finally {
    Pop-Location
  }

  Write-Host ""
  Write-Host "=== 4[$Mode]. qnn-context-binary-utility: Dump HTP v75 Metadata ==="
  & "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-utility.exe" `
    --context_binary $BinPath `
    --json_file $InfoJson
  if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-utility ($Mode) failed ($LASTEXITCODE)" }

  Write-Host ("[$Mode] Quant DLC: {0:N0} bytes | HTP v75 BIN: {1:N0} bytes" -f (Get-Item $QuantDlc).Length, (Get-Item $BinPath).Length)
}
