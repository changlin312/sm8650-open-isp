# ==============================================================================
# Build & optionally install SM8650 RawBurst (`com.sm8650.rawburst`)
# Uses local JDK 17 + Android SDK build-tools 36.1.0 (zero Gradle/network needed)
# All build artifacts stay inside git-ignored local_data/outputs/raw_burst_build/
# ==============================================================================

param(
  [string]$JdkHome = "C:\ANDROID\jdk-17",
  [string]$SdkHome = "C:\ANDROID\Sdk",
  [string]$BuildToolsVer = "36.1.0",
  [string]$PlatformVer = "android-36",
  [switch]$Install
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $AppDir "..\..")
$BuildDir = Join-Path $RepoRoot "local_data\outputs\raw_burst_build"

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

if (Test-Path $BuildDir) {
  Get-ChildItem $BuildDir -Exclude "debug.keystore" | Remove-Item -Recurse -Force
} else {
  New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}

$CompiledRes = Join-Path $BuildDir "res.zip"
$GenSrc = Join-Path $BuildDir "gen"
$ClassesDir = Join-Path $BuildDir "classes"
$DexDir = Join-Path $BuildDir "dex"
$UnalignedApk = Join-Path $BuildDir "rawburst-unaligned.apk"
$AlignedApk = Join-Path $BuildDir "rawburst-aligned.apk"
$FinalApk = Join-Path $BuildDir "sm8650-rawburst.apk"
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

Write-Host "=== 5. Add classes.dex to APK & zipalign ==="
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($UnalignedApk, [System.IO.Compression.ZipArchiveMode]::Update)
try {
  $dexEntry = $zip.GetEntry("classes.dex")
  if ($dexEntry) { $dexEntry.Delete() }
  [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, "$DexDir\classes.dex", "classes.dex") | Out-Null
} finally {
  $zip.Dispose()
}

& $ZipAlign -f 4 $UnalignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

Write-Host "=== 6. apksigner ==="
if (-not (Test-Path $Keystore)) {
  & $Keytool -genkeypair -v -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
  if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}
& $ApkSigner sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $FinalApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

Write-Host ("BUILT APK: $FinalApk (" + (Get-Item $FinalApk).Length + " B)")

if ($Install) {
  Write-Host "=== 7. adb install & grant CAMERA ==="
  adb install --no-streaming -r $FinalApk
  if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
  adb shell pm grant com.sm8650.rawburst android.permission.CAMERA 2>$null
  if ($LASTEXITCODE -ne 0) {
    Write-Warning "Auto-grant CAMERA blocked by ROM; tap Allow when launching SM8650 RawBurst."
  }
  Write-Host "INSTALLED: com.sm8650.rawburst"
}
