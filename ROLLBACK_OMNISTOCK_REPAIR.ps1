[CmdletBinding()]
param(
    [string]$ProjectRoot = (Get-Location).Path,
    [string]$BackupPath = ''
)
$ErrorActionPreference = 'Stop'

function Find-ProjectRoot([string]$Start) {
    $p = (Resolve-Path $Start).Path
    while ($p) {
        if ((Test-Path (Join-Path $p 'backend/app/main.py')) -and (Test-Path (Join-Path $p 'frontend/package.json'))) { return $p }
        $parent = Split-Path $p -Parent
        if (-not $parent -or $parent -eq $p) { break }
        $p = $parent
    }
    throw "Could not find OMNISTOCK project root from '$Start'."
}

$ProjectRoot = Find-ProjectRoot $ProjectRoot
if (-not $BackupPath) {
    $root = Join-Path $ProjectRoot '.omnistock_backups'
    $latest = Get-ChildItem $root -Directory -ErrorAction Stop | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $latest) { throw 'No OMNISTOCK backup found.' }
    $BackupPath = $latest.FullName
}
$BackupPath = (Resolve-Path $BackupPath).Path
$Snapshot = Join-Path $BackupPath 'source_snapshot'
if (-not (Test-Path $Snapshot)) { throw "Backup snapshot not found: $Snapshot" }

$CreatedList = Join-Path $BackupPath 'created_optional_files.txt'
if (Test-Path $CreatedList) {
    Get-Content $CreatedList | ForEach-Object { $f = Join-Path $ProjectRoot $_; if (Test-Path $f) { Remove-Item $f -Force } }
}

Get-ChildItem $Snapshot -File -Recurse | ForEach-Object {
    $rel = $_.FullName.Substring($Snapshot.Length).TrimStart('\','/')
    $dst = Join-Path $ProjectRoot $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Copy-Item $_.FullName $dst -Force
}

$CheckpointDir = Join-Path $ProjectRoot 'backend/data/checkpoints'
$LegacyCheckpointDir = Join-Path $BackupPath 'legacy_12x12_checkpoints'
if (Test-Path $CheckpointDir) {
    Get-ChildItem $CheckpointDir -File | Where-Object { $_.Extension -in @('.npz', '.json') } | Remove-Item -Force
}
if (Test-Path $LegacyCheckpointDir) {
    New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
    Get-ChildItem $LegacyCheckpointDir -File | ForEach-Object { Copy-Item $_.FullName (Join-Path $CheckpointDir $_.Name) -Force }
}
$ResultsDir = Join-Path $ProjectRoot 'backend/results'
$LegacyResultsDir = Join-Path $BackupPath 'legacy_12x12_results'
if (Test-Path $ResultsDir) {
    Get-ChildItem $ResultsDir -File | Where-Object { $_.Name -in @('evaluation.json', 'training_curves.json', 'summary.json') } | Remove-Item -Force
}
if (Test-Path $LegacyResultsDir) {
    New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
    Get-ChildItem $LegacyResultsDir -File | ForEach-Object { Copy-Item $_.FullName (Join-Path $ResultsDir $_.Name) -Force }
}
$DistDir = Join-Path $ProjectRoot 'frontend/dist'
$DistBackup = Join-Path $BackupPath 'previous_frontend_dist'
$DistWasAbsent = Join-Path $BackupPath 'frontend_dist_was_absent.txt'
if (Test-Path $DistBackup) {
    if (Test-Path $DistDir) { Remove-Item $DistDir -Recurse -Force }
    Copy-Item $DistBackup $DistDir -Recurse -Force
} elseif ((Test-Path $DistWasAbsent) -and (Test-Path $DistDir)) {
    Remove-Item $DistDir -Recurse -Force
}
$LegacyPrototypeBackup = Join-Path $BackupPath 'legacy_9x7_prototype'
if (Test-Path $LegacyPrototypeBackup) {
    Get-ChildItem $LegacyPrototypeBackup -Force | ForEach-Object {
        $dst = Join-Path $ProjectRoot $_.Name
        if (-not (Test-Path $dst)) { Copy-Item $_.FullName $ProjectRoot -Recurse -Force }
        else { Write-Warning "Could not auto-restore legacy item '$($_.Name)' because a new item already exists at the project root. The archived copy remains in $LegacyPrototypeBackup." }
    }
}
$VisualTarget = Join-Path $ProjectRoot 'OMNISTOCK_VISUAL_IMPLEMENTATION_PACK'
$previousVisual = Join-Path $BackupPath 'previous_visual_pack'
if (Test-Path $previousVisual) {
    if (Test-Path $VisualTarget) { Remove-Item $VisualTarget -Recurse -Force }
    Move-Item $previousVisual $VisualTarget
} elseif (Test-Path $VisualTarget) {
    Remove-Item $VisualTarget -Recurse -Force
}
Write-Host "Restored source files, 12x12 checkpoints/results and the legacy 9x7 prototype from $BackupPath" -ForegroundColor Green
