# Set up the Python environment on a new Windows machine (run once, from the project folder).
#
#   powershell -ExecutionPolicy Bypass -File setup_desktop.ps1 [-Venv <dir>]
#
# 1. needs Python 3.12 (install: `py install 3.12`, or the python.org 3.12 installer)
# 2. creates the venv OUTSIDE OneDrive (default %USERPROFILE%\venvs\meter, the path run_final.ps1 uses)
# 3. installs the exact package versions of requirements-lock.txt
# 4. import check (retried: Smart App Control can block a DLL on its first cloud lookup) and unit tests
param([string]$Venv = "$env:USERPROFILE\venvs\meter")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$base = $null
try { $base = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch {}
if (-not $base) { throw "Python 3.12 not found. Install it with 'py install 3.12' (or python.org 3.12.x) and rerun." }
Write-Host "Python 3.12: $base"

$py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    & $base -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

$ok = $false
foreach ($i in 1..5) {
    & $py -c "import numpy, polars, pyarrow, scipy.stats, sklearn.metrics, lightgbm; print('imports ok')"
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    Write-Host "import failed (attempt $i); retrying in 5 s"
    Start-Sleep -Seconds 5
}
if (-not $ok) { throw "package DLLs are blocked; see docs/MIGRATION.md (Smart App Control)" }

$env:PYTHONPATH = "src"
& $py -m unittest src/test_rules.py src/test_subrun.py
if ($LASTEXITCODE -ne 0) { throw "unit tests failed" }
Write-Host "Environment ready: $py"
Write-Host "Next: powershell -ExecutionPolicy Bypass -File run_final.ps1"
