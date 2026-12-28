# ==============================================================================
# Phase 1: Fast W8A16 Calibration Sweep on jdd_hp3_v1_fp32.dlc -> Meizu 21 HTP v75
# Avoids ultra-slow exhaustive mse/mse search (>10 min/model on CPU) so all
# on-device checks finish well inside the 25-minute phone window.
# Candidates (all fast ~20-60s quantize on CPU):
#   1. percentile 99.99 / min-max
#   2. percentile 99.90 / min-max
#   3. min-max / min-max (act_schema=symmetric)
#   4. entropy / min-max
# ==============================================================================

param(
  [string]$PythonExe = "C:\Users\17996\anaconda3\envs\sm8650-research\python.exe"
)

$ErrorActionPreference = "Continue"
$env:PYTHONNOUSERSITE = "1"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$BaseFp32Dlc = Join-Path $RepoRoot "local_data\qnn_binaries\jdd_hp3_v1_fp32.dlc"
$OutDir = Join-Path $RepoRoot "local_data\outputs"

$Candidates = @(
  @{ Name = "jdd_v1_cal_p9999_mm"; Act = "percentile"; Param = "min-max"; Pct = "99.99"; Schema = "" },
  @{ Name = "jdd_v1_cal_p9990_mm"; Act = "percentile"; Param = "min-max"; Pct = "99.90"; Schema = "" },
  @{ Name = "jdd_v1_cal_mm_sym";   Act = "min-max";    Param = "min-max"; Pct = "";      Schema = "symmetric" },
  @{ Name = "jdd_v1_cal_ent_mm";   Act = "entropy";    Param = "min-max"; Pct = "";      Schema = "" }
)

foreach ($c in $Candidates) {
  $name = $c.Name
  Write-Host "`n============================================================"
  Write-Host "CANDIDATE: $name (act=$($c.Act), param=$($c.Param), pct=$($c.Pct), schema=$($c.Schema))"
  Write-Host "============================================================"

  $compileArgs = @{
    ModelName = $name
    InputFp32Dlc = $BaseFp32Dlc
    SkipConverter = $true
    ActCalib = $c.Act
    ParamCalib = $c.Param
  }
  if ($c.Pct) { $compileArgs["PercentileValue"] = $c.Pct }
  if ($c.Schema) { $compileArgs["ActSchema"] = $c.Schema }
  & "$ScriptDir\compile_jdd_v75.ps1" @compileArgs
  if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Compile failed for $name ($LASTEXITCODE)"
    continue
  }

  $verifySub = "qnn_device_verify_$name"
  & "$ScriptDir\run_jdd_bench.ps1" -ModelName $name -DeviceVerifySubdir $verifySub
  if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARN] Bench returned $LASTEXITCODE for $name"
  }

  $profOut = adb shell 'su -c "export LD_LIBRARY_PATH=/data/local/tmp/sm8650_open_isp/jdd_bench/lib:/vendor/lib64; /data/local/tmp/sm8650_open_isp/jdd_bench/bin/qnn-profile-viewer --input_log /data/local/tmp/sm8650_open_isp/jdd_bench/out_u16_16/qnn-profiling-data_0.log --reader /data/local/tmp/sm8650_open_isp/jdd_bench/lib/libQnnHtpProfilingReader.so | grep \"Accelerator (execute excluding wait)\" | tail -n 6"'
  Write-Host "[PROF] $name :"
  Write-Host $profOut

  $devRoot = Join-Path $OutDir "$verifySub\root"
  $devShell = Join-Path $OutDir "$verifySub\shell"
  $verOutRoot = Join-Path $OutDir "qnn_pc_verify_$name"
  & $PythonExe "$ScriptDir\verify_jdd_w8a16_pc.py" `
    --skip-pc-run `
    --device-root-dir $devRoot `
    --device-shell-dir $devShell `
    --out-root $verOutRoot
}

Write-Host "`n[DONE] Fast calibration sweep complete!"
