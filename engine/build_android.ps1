# ==============================================================================
# Cross-compile sm8650-open-isp engine/ for Android arm64-v8a (SM8650)
# Build outputs go strictly into local_data/build_android_arm64/ (gitignored).
# ==============================================================================

param(
  [string]$SdkRoot = "C:\ANDROID\Sdk",
  [string]$QairtRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$AndroidPlatform = "android-33",
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
$BuildDir = Join-Path $RepoRoot "local_data\build_android_arm64"

if ($Clean -and (Test-Path $BuildDir)) {
  Remove-Item -Recurse -Force $BuildDir
}

# Auto-discover latest installed NDK and CMake under $SdkRoot
$NdkDir = Get-ChildItem -Directory (Join-Path $SdkRoot "ndk") -ErrorAction Stop |
  Sort-Object Name -Descending | Select-Object -First 1
if (-not $NdkDir) { throw "No Android NDK found in $SdkRoot\ndk" }
$Toolchain = Join-Path $NdkDir.FullName "build\cmake\android.toolchain.cmake"

$CmakeDir = Get-ChildItem -Directory (Join-Path $SdkRoot "cmake") -ErrorAction Stop |
  Sort-Object Name -Descending | Select-Object -First 1
if (-not $CmakeDir) { throw "No CMake found in $SdkRoot\cmake" }
$CmakeExe = Join-Path $CmakeDir.FullName "bin\cmake.exe"

$NinjaExe = (Get-Command ninja -ErrorAction SilentlyContinue).Source
if (-not $NinjaExe) {
  $cand = Join-Path $CmakeDir.FullName "bin\ninja.exe"
  if (Test-Path $cand) { $NinjaExe = $cand }
}
if (-not $NinjaExe) { throw "Ninja not found in PATH or CMake bin dir" }

Write-Host "NDK Toolchain : $Toolchain"
Write-Host "CMake         : $CmakeExe"
Write-Host "Ninja         : $NinjaExe"
Write-Host "QAIRT SDK     : $QairtRoot"
Write-Host "Build Dir     : $BuildDir"

$QairtFwd = $QairtRoot -replace "\\", "/"

& $CmakeExe -S $ScriptDir -B $BuildDir -G Ninja `
  "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
  "-DCMAKE_TOOLCHAIN_FILE=$Toolchain" `
  "-DANDROID_ABI=arm64-v8a" `
  "-DANDROID_PLATFORM=$AndroidPlatform" `
  "-DANDROID_STL=c++_static" `
  "-DCMAKE_BUILD_TYPE=Release" `
  "-DENABLE_QNN=ON" `
  "-DENABLE_OPENCL=ON" `
  "-DQAIRT_SDK_ROOT=$QairtFwd"

if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

& $CmakeExe --build $BuildDir -j 8
if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

$CliBin = Join-Path $BuildDir "raw_pipe_cli"
$LibSo = Join-Path $BuildDir "libmyrawpipe.so"
if (-not (Test-Path $CliBin)) { throw "Missing build artifact: $CliBin" }
if (-not (Test-Path $LibSo)) { throw "Missing build artifact: $LibSo" }

Write-Host ""
Write-Host "[OK] Built arm64-v8a artifacts:"
Get-Item $CliBin, $LibSo | Select-Object Name, Length, FullName | Format-Table -AutoSize
