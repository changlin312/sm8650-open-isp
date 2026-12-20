# ==============================================================================
# sm8650-open-isp Phase 0.2 — Qualcomm qnn-platform-validator Runner
# Pushes test binaries ONLY to /data/local/tmp/sm8650_open_isp/qnn_validator/
# Does NOT modify /vendor, /system, /data/adb/modules, or DCIM.
# ==============================================================================

param(
  [string]$SdkRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [switch]$Clean
)

$ErrorActionPreference = "Continue"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $OutDir "phase0_qnn_validator_$Stamp.txt"
$RemoteDir = "/data/local/tmp/sm8650_open_isp/qnn_validator"

if (-not (Test-Path "$SdkRoot\bin\aarch64-android\qnn-platform-validator")) {
  Write-Error "qnn-platform-validator not found under $SdkRoot"
  exit 1
}

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  Write-Error "No authorized ADB device connected."
  exit 1
}

Write-Host "Preparing isolated device dir: $RemoteDir"
adb shell "mkdir -p $RemoteDir/bin $RemoteDir/lib $RemoteDir/dsp"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BinFiles = @(
  "$SdkRoot\bin\aarch64-android\qnn-platform-validator"
)
$LibFiles = @(
  "$SdkRoot\lib\aarch64-android\libPlatformValidatorShared.so",
  "$SdkRoot\lib\aarch64-android\libQnnHtp.so",
  "$SdkRoot\lib\aarch64-android\libQnnHtpV75Stub.so",
  "$SdkRoot\lib\aarch64-android\libQnnHtpV75CalculatorStub.so",
  "$SdkRoot\lib\aarch64-android\libcalculator.so",
  "$SdkRoot\lib\aarch64-android\libQnnGpu.so"
)
$DspFiles = @(
  "$SdkRoot\lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so",
  "$SdkRoot\lib\hexagon-v75\unsigned\libCalculator_skel.so"
)

Write-Host "Pushing validator binary..."
foreach ($f in $BinFiles) {
  adb push $f "$RemoteDir/bin/"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "Pushing ARM64 runtime libs..."
foreach ($f in $LibFiles) {
  adb push $f "$RemoteDir/lib/"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "Pushing Hexagon v75 unsigned skel libs..."
foreach ($f in $DspFiles) {
  adb push $f "$RemoteDir/dsp/"
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

adb shell "chmod 755 $RemoteDir/bin/qnn-platform-validator && chmod -R a+rX $RemoteDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$RootScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"

echo "===== 0. CLI HELP ====="
$RemoteDir/bin/qnn-platform-validator --help 2>&1

echo ""
echo "===== 1. DSP (HTP v75) BACKEND — ROOT (su -c) ====="
$RemoteDir/bin/qnn-platform-validator --backend dsp --testBackend 2>&1
echo "EXIT_CODE=`$?"

echo ""
echo "===== 2. GPU (Adreno 750) BACKEND — ROOT (su -c) ====="
$RemoteDir/bin/qnn-platform-validator --backend gpu --testBackend 2>&1
echo "EXIT_CODE=`$?"

echo ""
echo "===== 4. SELINUX AVC CHECK ====="
dmesg 2>/dev/null | grep -iE 'avc:.*(qnn|validator|cdsp|adsprpc|qdsp|fastrpc)' | tail -n 20 || echo "(none)"
"@ -replace "`r", ""

$ShellScript = @"
export LD_LIBRARY_PATH=$RemoteDir/lib:/vendor/lib64
export ADSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
export CDSP_LIBRARY_PATH="$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"

echo "===== 3. DSP (HTP v75) BACKEND — NON-ROOT SHELL (uid=2000) ====="
id
$RemoteDir/bin/qnn-platform-validator --backend dsp --testBackend 2>&1
echo "EXIT_CODE=`$?"
"@ -replace "`r", ""

Write-Host "Running validator checks as ROOT (su -c sh)..."
$RootOut = $RootScript | adb shell "su -c sh" 2>&1 | Out-String

Write-Host "Running DSP validator check as NON-ROOT shell (uid=2000)..."
$ShellOut = $ShellScript | adb shell "sh" 2>&1 | Out-String

$Header = @(
  "===== QNN PLATFORM VALIDATOR REPORT =====",
  "DATE=$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')",
  "SDK_ROOT=$SdkRoot",
  "REMOTE_DIR=$RemoteDir",
  ""
) -join "`n"

$Full = $Header + "`n" + $RootOut.TrimEnd() + "`n`n" + $ShellOut.TrimEnd() + "`n"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($LogFile, ($Full -replace "`r`n", "`n"), $Utf8NoBom)

if ($Clean) {
  Write-Host "Cleaning $RemoteDir..."
  adb shell "rm -rf $RemoteDir"
}

Write-Host ""
Write-Host "Saved validator log: $LogFile"
