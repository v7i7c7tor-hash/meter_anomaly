# Offline continuation of the frozen context-feature experiments.
param([string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Run([string[]]$Arguments) {
    & $Py -X utf8 @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $Arguments" }
}
Run @("-m", "unittest", "discover", "-s", "src", "-p", "test_*.py")
Run @("src/explore_episodes.py")
Run @("src/explore_episodes.py", "--out", "outputs/episodes137", "--fold-seed", "137", "--configs",
      "all", "regularized", "residual_stop")
Run @("src/threshold_research.py")
Run @("src/compare_episodes.py", "--full", "episode", "nearflat", "all", "regularized", "length075", "residual_stop", "all_blend50")
# Add --export <recipe> to compare_episodes.py after reviewing the results.
# There are no network calls or Kaggle submission commands in this workflow.
