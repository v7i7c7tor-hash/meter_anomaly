# End-to-end reproduction of the final submission.
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Py <python.exe> -Cache <dir> -Out <dir>
# Total time on a 16-thread CPU: ~45 minutes. Peak RAM ~11 GB (row-level model).
param(
    [string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe",
    [string]$Cache = "$env:USERPROFILE\meter_cache",
    [string]$Out = "$env:USERPROFILE\meter_runs"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Join-Path $root "src")

# feature set used by the "old-feature" models (= current features minus these columns)
$OLD = "pk169,pk721,q721,bw720_n,fw720_n,te_smmz,te_smmz_n"

function Run([string[]]$a) {
    & $Py -X utf8 @a
    if ($LASTEXITCODE -ne 0) { throw "failed: $a" }
}

Run @("convert.py", $Cache)
Run @("features.py", $Cache)

# stage 1a: row-level LightGBM (5-fold grouped CV + final model + test predictions)
Run @("train.py", "--cache", $Cache, "--out", "$Out\v2b", "--tag", "v2b", "--drop", $OLD)
Run @("train.py", "--cache", $Cache, "--out", "$Out\v4", "--tag", "v4")

# stage 1b: run-level models (one sample per run of identical readings)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\R", "--row-oof", "$Out\v2b,v2b", "--tag", "R",
      "--n-seeds", "3", "--alpha", "0.5", "--drop", $OLD)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\R2", "--row-oof", "$Out\v4,v4", "--tag", "R2",
      "--n-seeds", "3", "--alpha", "0.5")
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\RC", "--row-oof", "$Out\v4,v4", "--tag", "RC",
      "--n-seeds", "2", "--alpha", "0.5", "--model", "cat")

# ensemble (equal weights) + low-segment smoothing + OOF-optimal threshold
Run @("blend.py", "--out", (Join-Path $root "submission.csv"), "--cache", $Cache, "--lseg-beta", "0.85",
      "--runs", "$Out\R,R", "$Out\R2,R2", "$Out\RC,RC", "$Out\v2b,v2b")
