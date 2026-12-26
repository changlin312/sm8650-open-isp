# ==============================================================================
# Build & optionally install SM8650 OpenISP (`com.sm8650.openisp`)
# Gradle + Kotlin/Compose + mochi-compose pipeline (preserves engine CMake build)
# All build artifacts stay strictly inside git-ignored local_data/outputs/
# ==============================================================================

param(
  [string]$JdkHome = "C:\ANDROID\jdk-17",
  [string]$SdkHome = "C:\ANDROID\Sdk",
  [string]$QairtRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$GradleBin = "",
  [switch]$SkipNativeBuild,
  [switch]$Install,
  [switch]$PushToDownload
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $AppDir "..\..")).Path
$BuildDir = Join-Path $RepoRoot "local_data\outputs\openisp_build"
$GradleBuildDir = Join-Path $RepoRoot "local_data\outputs\openisp_gradle_build"
$FinalApk = Join-Path $BuildDir "sm8650-openisp.apk"

if (-not $GradleBin) {
  $cmd = Get-Command gradle -ErrorAction SilentlyContinue
  if ($cmd) {
    $GradleBin = $cmd.Source
  } else {
    $cached = Get-ChildItem "$env:USERPROFILE\.gradle\wrapper\dists\gradle-8.13-bin" -Recurse -Filter "gradle.bat" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if ($cached) {
      $GradleBin = $cached
    } else {
      throw "Gradle not found. Install Gradle 8.13+ or pass -GradleBin <path-to-gradle.bat>."
    }
  }
}

if (-not $SkipNativeBuild) {
  Write-Host "=== 0. Build native engine (libmyrawpipe.so) ==="
  & (Join-Path $RepoRoot "engine\build_android.ps1") -SdkRoot $SdkHome -QairtRoot $QairtRoot
  if ($LASTEXITCODE -ne 0) { throw "Native engine build failed" }
}

$env:JAVA_HOME = $JdkHome
$env:ANDROID_HOME = $SdkHome
$env:ANDROID_SDK_ROOT = $SdkHome
$env:QAIRT_ROOT = $QairtRoot
$env:PATH = "$JdkHome\bin;$env:PATH"

Write-Host "=== 1. Gradle assembleRelease ==="
Push-Location $AppDir
try {
  & $GradleBin assembleRelease --no-daemon --console=plain
  if ($LASTEXITCODE -ne 0) { throw "Gradle assembleRelease failed" }
} finally {
  Pop-Location
}

$GradleApk = Join-Path $GradleBuildDir "outputs\apk\release\sm8650-openisp-release.apk"
if (-not (Test-Path $GradleApk)) {
  throw "Expected APK not found: $GradleApk"
}

New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
Copy-Item $GradleApk $FinalApk -Force
Write-Host ("BUILT APK: $FinalApk (" + [Math]::Round((Get-Item $FinalApk).Length / 1MB, 2) + " MB)")

if ($PushToDownload) {
  Write-Host "=== 2. adb push to /sdcard/Download/sm8650-openisp.apk ==="
  adb push $FinalApk /sdcard/Download/sm8650-openisp.apk
  if ($LASTEXITCODE -ne 0) { throw "adb push failed" }
  adb shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file:///sdcard/Download/sm8650-openisp.apk | Out-Null
  Write-Host "PUSHED: /sdcard/Download/sm8650-openisp.apk"
}

if ($Install) {
  Write-Host "=== 2. adb install & grant CAMERA ==="
  adb install --no-streaming -r $FinalApk
  if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  & adb shell pm grant com.sm8650.openisp android.permission.CAMERA 2>$null
  $grantExit = $LASTEXITCODE
  & adb shell pm grant com.sm8650.openisp android.permission.RECORD_AUDIO 2>$null
  $ErrorActionPreference = $prevEap
  if ($grantExit -ne 0) {
    Write-Warning "Auto-grant CAMERA blocked by ROM; tap Allow when launching SM8650 OpenISP."
  }
  Write-Host "INSTALLED: com.sm8650.openisp"
}
