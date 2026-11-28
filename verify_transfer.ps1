# Check a copied project against MANIFEST.sha256 (written by pack_for_desktop.ps1). Run in the extracted folder:
#
#   powershell -ExecutionPolicy Bypass -File verify_transfer.ps1
#
# Prints every missing or changed file and ends with OK / FAILED. Also runs `git fsck` when git is installed.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path "MANIFEST.sha256")) { throw "MANIFEST.sha256 not found (pack with pack_for_desktop.ps1)" }
$bad, $n = 0, 0
foreach ($line in [IO.File]::ReadAllLines((Join-Path $PSScriptRoot "MANIFEST.sha256"))) {
    if (-not $line) { continue }
    $hash, $rel = $line.Substring(0, 64), $line.Substring(66)
    $n++
    if (-not (Test-Path -LiteralPath $rel)) { Write-Host "MISSING  $rel"; $bad++; continue }
    if ((Get-FileHash -LiteralPath $rel -Algorithm SHA256).Hash -ne $hash) { Write-Host "CHANGED  $rel"; $bad++ }
    if ($n % 500 -eq 0) { Write-Host "  checked $n files" }
}
if (Get-Command git -ErrorAction SilentlyContinue) {
    if (Test-Path ".git") { git fsck --no-progress; if ($LASTEXITCODE -ne 0) { Write-Host "git fsck reported problems"; $bad++ } }
}
if ($bad) { Write-Host "FAILED: $bad problem(s) in $n files"; exit 1 }
Write-Host "OK: all $n files match MANIFEST.sha256"
