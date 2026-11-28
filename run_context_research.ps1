# Offline feature ablations. Reads only existing competition-derived caches.
# Builds 24 model configurations, each with five building folds and a final fit.
param(
    [string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Run([string[]]$Arguments) {
    & $Py -X utf8 @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Research step failed: $Arguments" }
}

foreach ($seed in @(42, 137)) {
    if (-not (Test-Path "cache/runs_min2_f5_s$seed.npz")) {
        Run @("src/research_runs.py", "--cache", "cache", "--seed", "$seed", "--prepare-only")
    }
}

Run @("-m", "unittest", "discover", "-s", "src", "-p", "test_*.py")
Run @("src/explore_context.py", "--configs", "control", "context", "regime", "both", "--seeds", "17", "1", "--threads", "8")
Run @("src/explore_context.py", "--configs", "control", "context", "regime", "both", "--seeds", "2", "3", "--threads", "4")
Run @("src/explore_context.py", "--out", "outputs/context137", "--fold-seed", "137", "--configs",
      "control", "context", "regime", "both", "--seeds", "17", "1", "--threads", "4")
Run @("src/compare_context.py")
Run @("src/compare_context_splits.py")

# Export a named recipe only after inspecting outputs/context_comparison/comparison.json.
# This script never invokes Kaggle, uses Public scores, or uploads a submission.
