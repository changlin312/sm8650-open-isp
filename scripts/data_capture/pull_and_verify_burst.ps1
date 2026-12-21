# ==============================================================================
# Pull RAW burst folders from `com.sm8650.rawburst` into local_data/raw_datasets/
# and run scientific DNG verification.
# ==============================================================================

param(
  [string]$BurstName = "",
  [switch]$ListOnly
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$LocalRawDir = Join-Path $RepoRoot "local_data\raw_datasets"
$RemoteBase = "/sdcard/Android/data/com.sm8650.rawburst/files/bursts"
$Verifier = Join-Path $ScriptDir "verify_burst_dng.py"

New-Item -ItemType Directory -Path $LocalRawDir -Force | Out-Null

$RemoteList = (adb shell "ls -1 $RemoteBase 2>/dev/null" | Out-String).Trim()
if (-not $RemoteList) {
  Write-Host "No bursts found in $RemoteBase"
  exit 0
}
$Bursts = $RemoteList -split "`r?`n" | Where-Object { $_ -ne "" } | Sort-Object

Write-Host "Remote bursts ($($Bursts.Count)):"
$Bursts | ForEach-Object { Write-Host "  - $_" }
if ($ListOnly) { exit 0 }

$Targets = if ($BurstName) { @($BurstName) } else { $Bursts }
$PulledDirs = @()

foreach ($name in $Targets) {
  $dst = Join-Path $LocalRawDir $name
  Write-Host ""
  Write-Host "Pulling $name -> $dst ..."
  adb pull "$RemoteBase/$name" $LocalRawDir
  if ($LASTEXITCODE -ne 0) { throw "adb pull failed for $name" }
  $PulledDirs += $dst
}

Write-Host ""
python $Verifier @PulledDirs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
