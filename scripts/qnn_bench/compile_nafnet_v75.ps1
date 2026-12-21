# ==============================================================================
# sm8650-open-isp Phase 0.2 — Compile NAFNet-DeNoise W8A16 DLC -> SM8650 HTP v75 .bin
# Runs on Windows x86_64 host using QAIRT 2.53.0
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-qairt\python.exe",
  [string]$DlcPath = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")

if (-not $DlcPath) {
  $DlcPath = Join-Path $RepoRoot "local_data\checkpoints\nafnet_denoise-qnn_dlc-w8a16\nafnet_denoise.dlc"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "local_data\qnn_binaries"
}
$InfoOutDir = Join-Path $RepoRoot "local_data\outputs"

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
New-Item -ItemType Directory -Path $InfoOutDir -Force | Out-Null

$BinName = "nafnet_denoise_w8a16_v75"
$BinPath = Join-Path $OutDir "$BinName.bin"
$InfoJson = Join-Path $InfoOutDir "nafnet_v75_info.json"

$env:QNN_SDK_ROOT = $SdkRoot
$env:QAIRT_SDK_ROOT = $SdkRoot
$env:PYTHONPATH = "$SdkRoot\lib\python"
$env:PATH = "$SdkRoot\bin\x86_64-windows-msvc;$SdkRoot\lib\x86_64-windows-msvc;$env:PATH"

Write-Host "=== 1. Inspect QNN DLC ==="
$DlcInfo = "$SdkRoot\bin\x86_64-windows-msvc\qairt-dlc-info"
& $PythonExe $DlcInfo -i $DlcPath | Tee-Object -FilePath (Join-Path $InfoOutDir "nafnet_dlc_info.txt") | Select-Object -First 60

Write-Host ""
Write-Host "=== 2. Compile DLC -> SM8650 HTP v75 Context Binary ==="
Push-Location $ScriptDir
try {
  & "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-generator.exe" `
    --backend "$SdkRoot\lib\x86_64-windows-msvc\QnnHtp.dll" `
    --dlc_path $DlcPath `
    --output_dir $OutDir `
    --binary_file $BinName `
    --config_file "htp_sm8650_compile_config.json"
  if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-generator failed with exit code $LASTEXITCODE" }
} finally {
  Pop-Location
}

Write-Host ""
Write-Host "=== 3. Inspect Context Binary Metadata ==="
& "$SdkRoot\bin\x86_64-windows-msvc\qnn-context-binary-utility.exe" `
  --context_binary $BinPath `
  --json_file $InfoJson
if ($LASTEXITCODE -ne 0) { throw "qnn-context-binary-utility failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host ("DLC size : " + (Get-Item $DlcPath).Length + " bytes")
Write-Host ("BIN size : " + (Get-Item $BinPath).Length + " bytes")
Write-Host "Info JSON: $InfoJson"
