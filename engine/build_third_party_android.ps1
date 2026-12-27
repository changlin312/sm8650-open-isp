# ==============================================================================
# Cross-compile libjpeg-turbo (3.1.0, ARM64 NEON SIMD) & libultrahdr (v1.4.0)
# as static libraries into local_data/third_party/install_arm64/ (gitignored).
# ==============================================================================

param(
  [string]$SdkRoot = "C:\ANDROID\Sdk",
  [string]$AndroidPlatform = "android-31",
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
$ThirdPartyRoot = Join-Path $RepoRoot "local_data\third_party"
$InstallDir = Join-Path $ThirdPartyRoot "install_arm64"
$JpegSrc = Join-Path $ThirdPartyRoot "libjpeg-turbo"
$UhdrSrc = Join-Path $ThirdPartyRoot "libultrahdr"

if (-not (Test-Path $JpegSrc)) { throw "Missing $JpegSrc (clone libjpeg-turbo 3.1.0 first)" }
if (-not (Test-Path $UhdrSrc)) { throw "Missing $UhdrSrc (clone libultrahdr v1.4.0 first)" }

$NdkDir = Get-ChildItem -Directory (Join-Path $SdkRoot "ndk") -ErrorAction Stop |
  Sort-Object Name -Descending | Select-Object -First 1
$Toolchain = Join-Path $NdkDir.FullName "build\cmake\android.toolchain.cmake"

$CmakeDir = Get-ChildItem -Directory (Join-Path $SdkRoot "cmake") -ErrorAction Stop |
  Sort-Object Name -Descending | Select-Object -First 1
$CmakeExe = Join-Path $CmakeDir.FullName "bin\cmake.exe"
$NinjaExe = (Get-Command ninja -ErrorAction SilentlyContinue).Source
if (-not $NinjaExe) { $NinjaExe = Join-Path $CmakeDir.FullName "bin\ninja.exe" }

$JpegBuild = Join-Path $ThirdPartyRoot "build_jpeg_arm64"
$UhdrBuild = Join-Path $ThirdPartyRoot "build_uhdr_arm64"

if ($Clean) {
  Remove-Item -Recurse -Force $JpegBuild, $UhdrBuild, $InstallDir -ErrorAction SilentlyContinue
}

$InstallFwd = $InstallDir -replace "\\", "/"
$CFlags = "-O3 -march=armv8.2-a+fp16+dotprod"

Write-Host "=== 1. Building libjpeg-turbo (arm64-v8a NEON static) ==="
& $CmakeExe -S $JpegSrc -B $JpegBuild -G Ninja `
  "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
  "-DCMAKE_TOOLCHAIN_FILE=$Toolchain" `
  "-DANDROID_ABI=arm64-v8a" `
  "-DANDROID_PLATFORM=$AndroidPlatform" `
  "-DANDROID_STL=c++_static" `
  "-DCMAKE_BUILD_TYPE=Release" `
  "-DCMAKE_C_FLAGS=$CFlags" `
  "-DCMAKE_INSTALL_PREFIX=$InstallFwd" `
  "-DENABLE_SHARED=OFF" `
  "-DENABLE_STATIC=ON" `
  "-DWITH_TURBOJPEG=ON" `
  "-DWITH_SIMD=ON" `
  "-DWITH_TOOLS=OFF"
if ($LASTEXITCODE -ne 0) { throw "libjpeg-turbo configure failed" }

& $CmakeExe --build $JpegBuild --target install -j 8
if ($LASTEXITCODE -ne 0) { throw "libjpeg-turbo build failed" }

Write-Host "=== 2. Building libultrahdr (arm64-v8a static) ==="
$JpegIncFwd = "$InstallFwd/include"
$JpegLibFwd = "$InstallFwd/lib/libjpeg.a"
& $CmakeExe -S $UhdrSrc -B $UhdrBuild -G Ninja `
  "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
  "-DCMAKE_TOOLCHAIN_FILE=$Toolchain" `
  "-DANDROID_ABI=arm64-v8a" `
  "-DANDROID_PLATFORM=$AndroidPlatform" `
  "-DANDROID_STL=c++_static" `
  "-DCMAKE_BUILD_TYPE=Release" `
  "-DCMAKE_C_FLAGS=$CFlags" `
  "-DCMAKE_CXX_FLAGS=$CFlags" `
  "-DCMAKE_INSTALL_PREFIX=$InstallFwd" `
  "-DBUILD_SHARED_LIBS=OFF" `
  "-DUHDR_BUILD_DEPS=OFF" `
  "-DUHDR_BUILD_EXAMPLES=OFF" `
  "-DUHDR_BUILD_TESTS=OFF" `
  "-DUHDR_BUILD_BENCHMARK=OFF" `
  "-DUHDR_BUILD_FUZZERS=OFF" `
  "-DUHDR_BUILD_JAVA=OFF" `
  "-DUHDR_ENABLE_INSTALL=ON" `
  "-DJPEG_INCLUDE_DIR=$JpegIncFwd" `
  "-DJPEG_LIBRARY=$JpegLibFwd"
if ($LASTEXITCODE -ne 0) { throw "libultrahdr configure failed" }

& $CmakeExe --build $UhdrBuild --target uhdr -j 8
if ($LASTEXITCODE -ne 0) { throw "libultrahdr build failed" }

Copy-Item -Force (Join-Path $UhdrBuild "libuhdr.a") (Join-Path $InstallDir "lib\libuhdr.a")
Copy-Item -Force (Join-Path $UhdrSrc "ultrahdr_api.h") (Join-Path $InstallDir "include\ultrahdr_api.h")

Write-Host ""
Write-Host "[OK] Built static ARM64 libs in ${InstallDir}:"
Get-ChildItem (Join-Path $InstallDir "lib") | Select-Object Name, Length | Format-Table -AutoSize
