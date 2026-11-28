# One-command reproduction of the final submission from the five competition CSV files in data/.
#
#   powershell -ExecutionPolicy Bypass -File run_final.ps1 [-Py <python.exe>] [-Force]
#
# Output: submissions/sub_rep_th34_bc_mag.csv (+ .json with SHA-256). Public 0.94973 (2026-11-26).
# Pipeline (docs/research_20261122_params.md, docs/research_20261122_rule_a2.md):
#   convert -> row features -> row model row42 (10% blend, single rows) -> run matrices -> run features
#   -> fold-local target encoding for 5 building splits -> 50 run models (5 splits x 5 folds x seeds 17/1,
#   900 rounds) -> mean test prediction -> rule A, rules B + C, magnitude rule, threshold 0.34.
# Every step is skipped when its output exists (resumable); -Force rebuilds everything.
# Time on an 8-core / 16-thread laptop: 40 min (verified bit-exact from a clean folder, 2026-11-26). Peak RAM ~11 GB.
# Uses only data/ (Competition Data). No network access, nothing is uploaded.
param(
    [string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"

function Run([string[]]$a) {
    $t = Get-Date
    Write-Host ">> $($a -join ' ')"
    & $Py -X utf8 @a
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $a" }
    Write-Host ("   done in {0:N1} min" -f ((Get-Date) - $t).TotalMinutes)
}
function Need([string]$path) { return $Force -or -not (Test-Path $path) }

foreach ($f in "training_set.csv", "test_set.csv", "building_data.csv", "site_data.csv", "sample_submission.csv") {
    if (-not (Test-Path "data\$f")) { throw "missing data\$f (download it from the Competition Data page)" }
}
if ($Force) {
    foreach ($d in "cache", "outputs\row42", "outputs\context42", "outputs\param8") {
        if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    }
}

Run @("-m", "unittest", "src/test_rules.py", "src/test_subrun.py")
if (Need "cache\train.parquet") { Run @("src/convert.py", "cache") }
if (Need "cache\feat_test.parquet") { Run @("src/features.py", "cache") }
if (Need "outputs\row42\row42_test.npy") {
    Run @("src/train.py", "--cache", "cache", "--out", "outputs/row42", "--tag", "row42",
          "--rounds", "2200", "--patience", "150", "--leaves", "63", "--min-leaf", "300")
}
if (Need "cache\runs_min2_f5_s42.npz") { Run @("src/research_runs.py", "--cache", "cache", "--seed", "42", "--prepare-only") }
if (Need "outputs\context42\features.npz") { Run @("src/param_audit.py", "features") }
Run @("src/param_audit.py", "te", "--splits", "42", "137", "7", "2024", "99")      # skips existing splits
Run @("src/param_audit.py", "repeat")                                               # skips existing fold models

$ref = "submissions\reference\sub_rep_th34_bc_mag.csv"
$args2 = @("src/export_rep.py", "--threshold", "0.34", "--out", "submissions/sub_rep_th34_bc_mag.csv")
if (Test-Path $ref) { $args2 += @("--reference", $ref) }
Run $args2
Write-Host "Final file: submissions\sub_rep_th34_bc_mag.csv (expected SHA-256 0638ea81... on the original machine)"
