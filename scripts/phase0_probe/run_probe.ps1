# ==============================================================================
# sm8650-open-isp Phase 0 Read-Only Device Probe Runner (Windows PowerShell 5.1)
# STRICTLY READ-ONLY: writes zero files to the connected Android device.
# ==============================================================================

$ErrorActionPreference = "Continue"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$OutDir = Join-Path $RepoRoot "local_data\outputs"
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$ProbeOut = Join-Path $OutDir "phase0_system_probe_$Stamp.txt"
$CamOut = Join-Path $OutDir "phase0_camera_dumpsys_$Stamp.txt"

Write-Host "Checking ADB device..."
$Devices = adb devices -l
Write-Host $Devices
if (-not ($Devices | Select-String -Pattern "\sdevice(\s|$)")) {
  Write-Error "No authorized ADB device connected."
  exit 1
}

Write-Host "Running root read-only probe script via stdin..."
$ShPath = Join-Path $ScriptDir "probe_device.sh"
$ShContent = ([System.IO.File]::ReadAllText($ShPath, [System.Text.Encoding]::UTF8)) -replace "`r", ""

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$RootResult = $ShContent | adb shell "su -c sh" 2>&1 | Out-String

Write-Host "Running non-root (shell uid=2000) FastRPC permission check..."
$NonRootCmd = 'id; ls -laZ /dev/fastrpc* /dev/adsprpc* 2>&1; for f in /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure /dev/adsprpc-smd; do if [ -e "$f" ]; then r=no; w=no; [ -r "$f" ] && r=yes; [ -w "$f" ] && w=yes; echo "$f: r=$r w=$w"; fi; done'
$NonRootResult = adb shell $NonRootCmd 2>&1 | Out-String

$FullProbe = $RootResult.TrimEnd() + "`n`n===== 4. NON-ROOT (uid=2000) FASTRPC CHECK =====`n" + $NonRootResult.TrimEnd() + "`n"
[System.IO.File]::WriteAllText($ProbeOut, ($FullProbe -replace "`r`n", "`n"), $Utf8NoBom)

Write-Host "Capturing dumpsys media.camera..."
$CamResult = adb shell "dumpsys media.camera" 2>&1 | Out-String
[System.IO.File]::WriteAllText($CamOut, ($CamResult -replace "`r`n", "`n"), $Utf8NoBom)

Write-Host ""
Write-Host "Saved system probe   : $ProbeOut"
Write-Host "Saved camera dumpsys : $CamOut"
Write-Host ("Camera dumpsys bytes : " + (Get-Item $CamOut).Length)
