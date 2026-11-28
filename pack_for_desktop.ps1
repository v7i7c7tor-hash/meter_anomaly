# Pack the project for another machine.
#
#   powershell -ExecutionPolicy Bypass -File pack_for_desktop.ps1 [-Out <zip>] [-Full]
#
# Default (about 0.3 GB zipped): code, docs, data, git history, the key submissions and every submission .json.
# -Full: the WHOLE project folder (cache/, outputs/, all submissions; about 9 GB) -> nothing has to be retrained.
# Both: a copy of the Claude Code project memory goes to docs/claude_memory/, and MANIFEST.sha256 lists the
# SHA-256 of every packed file so verify_transfer.ps1 can check the copy on the other machine.
param(
    [string]$Out = "$env:USERPROFILE\meter_anomaly_transfer.zip",
    [switch]$Full
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$root = (Get-Location).Path

# Claude Code keeps project memory outside the project; copy it in so it travels with the files.
$mem = Get-ChildItem "$env:USERPROFILE\.claude\projects" -Directory -ErrorAction SilentlyContinue |
       Where-Object { $_.Name -like "*meter-anomaly" } | ForEach-Object { Join-Path $_.FullName "memory" } |
       Where-Object { Test-Path $_ } | Select-Object -First 1
if ($mem) {
    New-Item -ItemType Directory -Force "docs\claude_memory" | Out-Null
    Copy-Item "$mem\*.md" "docs\claude_memory\" -Force
    Write-Host "copied Claude memory from $mem"
}

if ($Full) {
    $items = Get-ChildItem -Force | Where-Object { $_.Name -ne "MANIFEST.sha256" } | ForEach-Object Name
} else {
    $keep = @("sub_rep_th34_bc_mag.csv", "probe_rep_th34.csv", "sub_r900c_bc_mag.csv", "sub_r900c_mag.csv")
    $items = @("README.md", ".gitignore", "requirements.txt", "requirements-lock.txt", "docs", "src", "data",
               "submissions\reference") + (Get-ChildItem "*.ps1" | ForEach-Object Name) +
             (Get-ChildItem "submissions\*.json" | ForEach-Object { "submissions\" + $_.Name }) +
             ($keep | Where-Object { Test-Path "submissions\$_" } | ForEach-Object { "submissions\$_" })
    if (Test-Path ".git") { $items += ".git" }
}

# checksum list of every file that goes into the archive (git internals excluded: git checks itself)
Write-Host "hashing files..."
$files = foreach ($it in $items) {
    if (Test-Path $it -PathType Container) {
        Get-ChildItem $it -Recurse -File -Force | Where-Object { $_.FullName -notmatch "\\__pycache__\\" }
    } else { Get-Item $it -Force }
}
$files = $files | Where-Object { $_.FullName -notmatch "\\\.git\\" }
$lines = foreach ($f in $files) {
    $rel = $f.FullName.Substring($root.Length + 1)
    "{0}  {1}" -f (Get-FileHash $f.FullName -Algorithm SHA256).Hash, $rel
}
[IO.File]::WriteAllLines((Join-Path $root "MANIFEST.sha256"), [string[]]$lines, (New-Object Text.UTF8Encoding $false))
$gb = ($files | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("{0} files, {1:N2} GB before compression" -f $lines.Count, $gb)
$items += "MANIFEST.sha256"

if (Test-Path $Out) { Remove-Item $Out }
$tar = Join-Path $env:SystemRoot "System32\tar.exe"     # Windows bsdtar (writes .zip with -a); not Git's tar
& $tar -a -c -f $Out --exclude "__pycache__" @items
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
$h = (Get-FileHash $Out -Algorithm SHA256).Hash
# sidecar with the zip's own hash: copy it together with the zip and compare on the other machine
[IO.File]::WriteAllText("$Out.sha256", "$h  $(Split-Path $Out -Leaf)`r`n")
"{0}  {1:N2} GB  SHA-256 {2}" -f $Out, ((Get-Item $Out).Length / 1GB), $h
