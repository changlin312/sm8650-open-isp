# ==============================================================================
# Build & optionally install SM8650 OpenISP (`com.sm8650.openisp`)
# Zero-Gradle pipeline: engine CMake -> aapt2 -> javac -> d8 -> pack .so/assets -> zipalign -> apksigner
# All build artifacts stay strictly inside git-ignored local_data/outputs/openisp_build/
# ==============================================================================

param(
  [string]$JdkHome = "C:\ANDROID\jdk-17",
  [string]$SdkHome = "C:\ANDROID\Sdk",
  [string]$QairtRoot = "C:\QualcomnSDK\qairt\2.53.0.261127",
  [string]$BuildToolsVer = "36.1.0",
  [string]$PlatformVer = "android-36",
  [switch]$SkipNativeBuild,
  [switch]$Install,
  [switch]$PushToDownload
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $AppDir "..\..")).Path
$BuildDir = Join-Path $RepoRoot "local_data\outputs\openisp_build"

$Aapt2 = "$SdkHome\build-tools\$BuildToolsVer\aapt2.exe"
$D8 = "$SdkHome\build-tools\$BuildToolsVer\d8.bat"
$ZipAlign = "$SdkHome\build-tools\$BuildToolsVer\zipalign.exe"
$ApkSigner = "$SdkHome\build-tools\$BuildToolsVer\apksigner.bat"
$AndroidJar = "$SdkHome\platforms\$PlatformVer\android.jar"
$Javac = "$JdkHome\bin\javac.exe"
$Keytool = "$JdkHome\bin\keytool.exe"

foreach ($tool in @($Aapt2, $D8, $ZipAlign, $ApkSigner, $AndroidJar, $Javac, $Keytool)) {
  if (-not (Test-Path $tool)) { throw "Missing tool: $tool" }
}

if (-not $SkipNativeBuild) {
  Write-Host "=== 0. Build native engine (libmyrawpipe.so) ==="
  & (Join-Path $RepoRoot "engine\build_android.ps1") -SdkRoot $SdkHome -QairtRoot $QairtRoot
  if ($LASTEXITCODE -ne 0) { throw "Native engine build failed" }
}

$EngineSo = Join-Path $RepoRoot "local_data\build_android_arm64\libmyrawpipe.so"
$QnnHtpSo = Join-Path $QairtRoot "lib\aarch64-android\libQnnHtp.so"
$QnnStubSo = Join-Path $QairtRoot "lib\aarch64-android\libQnnHtpV75Stub.so"
$QnnSysSo = Join-Path $QairtRoot "lib\aarch64-android\libQnnSystem.so"
$QnnSkelSo = Join-Path $QairtRoot "lib\hexagon-v75\unsigned\libQnnHtpV75Skel.so"
$ModelBin = Join-Path $RepoRoot "local_data\qnn_binaries\pmrid_hp3_eld_v1_w8a16_v75.bin"
$ModelIszBin = Join-Path $RepoRoot "local_data\qnn_binaries\pmrid_hp3_isz_v1_w8a16_v75.bin"
$NoiseJson = Join-Path $RepoRoot "manifests\hp3_eld_noise_profile_1.0x.json"
$NoiseIszJson = Join-Path $RepoRoot "manifests\hp3_eld_noise_profile_2.0x.json"
$NoiseUwJson = Join-Path $RepoRoot "manifests\uw_eld_noise_profile_0.7x.json"

foreach ($req in @($EngineSo, $QnnHtpSo, $QnnStubSo, $QnnSysSo, $QnnSkelSo, $ModelBin, $ModelIszBin, $NoiseJson, $NoiseIszJson, $NoiseUwJson)) {
  if (-not (Test-Path $req)) { throw "Missing required asset/library: $req" }
}

if (Test-Path $BuildDir) {
  Get-ChildItem $BuildDir -Exclude "debug.keystore" | Remove-Item -Recurse -Force
} else {
  New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}

$CompiledRes = Join-Path $BuildDir "res.zip"
$GenSrc = Join-Path $BuildDir "gen"
$ClassesDir = Join-Path $BuildDir "classes"
$DexDir = Join-Path $BuildDir "dex"
$UnalignedApk = Join-Path $BuildDir "openisp-unaligned.apk"
$AlignedApk = Join-Path $BuildDir "openisp-aligned.apk"
$FinalApk = Join-Path $BuildDir "sm8650-openisp.apk"
$Keystore = Join-Path $BuildDir "debug.keystore"

New-Item -ItemType Directory -Path $GenSrc, $ClassesDir, $DexDir -Force | Out-Null

$env:JAVA_HOME = $JdkHome
$env:PATH = "$JdkHome\bin;$env:PATH"

Write-Host "=== 1. aapt2 compile ==="
& $Aapt2 compile --dir "$AppDir\res" -o $CompiledRes
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

Write-Host "=== 2. aapt2 link ==="
& $Aapt2 link -I $AndroidJar --manifest "$AppDir\AndroidManifest.xml" --java $GenSrc -o $UnalignedApk $CompiledRes --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "=== 3. javac ==="
$JavaFiles = @(Get-ChildItem "$AppDir\src", $GenSrc -Recurse -Filter "*.java" | Select-Object -ExpandProperty FullName)
& $Javac --release 11 -encoding UTF-8 -cp $AndroidJar -d $ClassesDir $JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

Write-Host "=== 4. d8 ==="
$ClassFiles = @(Get-ChildItem $ClassesDir -Recurse -Filter "*.class" | Select-Object -ExpandProperty FullName)
& $D8 --lib $AndroidJar --min-api 31 --output $DexDir $ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "=== 5. Pack classes.dex + lib/arm64-v8a/*.so + assets/models/* ==="
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($UnalignedApk, [System.IO.Compression.ZipArchiveMode]::Update)
try {
  function Add-ZipFile([string]$src, [string]$entryName, [System.IO.Compression.CompressionLevel]$level) {
    $old = $zip.GetEntry($entryName)
    if ($old) { $old.Delete() }
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $src, $entryName, $level) | Out-Null
  }

  Add-ZipFile "$DexDir\classes.dex" "classes.dex" ([System.IO.Compression.CompressionLevel]::Optimal)
  Add-ZipFile $EngineSo   "lib/arm64-v8a/libmyrawpipe.so"      ([System.IO.Compression.CompressionLevel]::Fastest)
  Add-ZipFile $QnnHtpSo   "lib/arm64-v8a/libQnnHtp.so"         ([System.IO.Compression.CompressionLevel]::Fastest)
  Add-ZipFile $QnnStubSo  "lib/arm64-v8a/libQnnHtpV75Stub.so"  ([System.IO.Compression.CompressionLevel]::Fastest)
  Add-ZipFile $QnnSysSo   "lib/arm64-v8a/libQnnSystem.so"      ([System.IO.Compression.CompressionLevel]::Fastest)
  Add-ZipFile $QnnSkelSo  "lib/arm64-v8a/libQnnHtpV75Skel.so"  ([System.IO.Compression.CompressionLevel]::Fastest)
  # Uncompressed assets so AssetManager.openFd().getLength() works reliably
  Add-ZipFile $ModelBin     "assets/models/pmrid_hp3_eld_v1_w8a16_v75.bin"      ([System.IO.Compression.CompressionLevel]::NoCompression)
  Add-ZipFile $ModelIszBin  "assets/models/pmrid_hp3_isz_v1_w8a16_v75.bin"      ([System.IO.Compression.CompressionLevel]::NoCompression)
  Add-ZipFile $NoiseJson    "assets/models/hp3_eld_noise_profile_1.0x.json"     ([System.IO.Compression.CompressionLevel]::NoCompression)
  Add-ZipFile $NoiseIszJson "assets/models/hp3_eld_noise_profile_2.0x.json"     ([System.IO.Compression.CompressionLevel]::NoCompression)
  Add-ZipFile $NoiseUwJson  "assets/models/uw_eld_noise_profile_0.7x.json"      ([System.IO.Compression.CompressionLevel]::NoCompression)
} finally {
  $zip.Dispose()
}

Write-Host "=== 6. zipalign -p -f 4 ==="
& $ZipAlign -p -f 4 $UnalignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

Write-Host "=== 7. apksigner ==="
if (-not (Test-Path $Keystore)) {
  & $Keytool -genkeypair -v -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
  if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}
& $ApkSigner sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $FinalApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

Write-Host ("BUILT APK: $FinalApk (" + [Math]::Round((Get-Item $FinalApk).Length / 1MB, 2) + " MB)")

if ($PushToDownload) {
  Write-Host "=== 8. adb push to /sdcard/Download/sm8650-openisp.apk ==="
  adb push $FinalApk /sdcard/Download/sm8650-openisp.apk
  if ($LASTEXITCODE -ne 0) { throw "adb push failed" }
  adb shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file:///sdcard/Download/sm8650-openisp.apk | Out-Null
  Write-Host "PUSHED: /sdcard/Download/sm8650-openisp.apk"
}

if ($Install) {
  Write-Host "=== 8. adb install & grant CAMERA ==="
  adb install --no-streaming -r $FinalApk
  if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
  adb shell pm grant com.sm8650.openisp android.permission.CAMERA 2>$null
  if ($LASTEXITCODE -ne 0) {
    Write-Warning "Auto-grant CAMERA blocked by ROM; tap Allow when launching SM8650 OpenISP."
  }
  Write-Host "INSTALLED: com.sm8650.openisp"
}
