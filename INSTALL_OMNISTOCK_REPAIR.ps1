[CmdletBinding()]
param(
    [string]$ProjectRoot = (Get-Location).Path,
    [switch]$RunChecks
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
    throw "Could not find OMNISTOCK project root from '$Start'. Pass -ProjectRoot with the folder containing backend and frontend."
}

$ProjectRoot = Find-ProjectRoot $ProjectRoot
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { throw 'Python was not found on PATH. Activate the project virtual environment and rerun.' }
if ($RunChecks) {
    if (-not (Test-Path (Join-Path $ProjectRoot 'frontend/node_modules'))) {
        throw 'Run checks require frontend dependencies. From frontend, run npm install before invoking -RunChecks.'
    }
    & $Python.Source -c "import numpy, fastapi, pydantic, pytest"
    if ($LASTEXITCODE -ne 0) { throw 'Run checks require backend dependencies and pytest. From backend run: python -m pip install -r requirements.txt; then python -m pip install pytest.' }
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Run checks require npm on PATH. Install Node.js before using -RunChecks.' }
}
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$BackupRoot = Join-Path $ProjectRoot '.omnistock_backups'
$Backup = Join-Path $BackupRoot "repair_$Stamp"
$Snapshot = Join-Path $Backup 'source_snapshot'
New-Item -ItemType Directory -Force -Path $Snapshot | Out-Null

$RelativeFiles = @(
    'backend/app/environment/layout.py',
    'backend/app/environment/env.py',
    'backend/app/algorithms/agents.py',
    'backend/app/training/train.py',
    'backend/app/services/simulation.py',
    'backend/app/services/reporting.py',
    'backend/app/main.py',
    'backend/app/assistant/commands.py',
    'OMNISTOCK.md',
    'docs/VOICE_AND_REPORTING.md',
    'docs/FRONTEND_TRANSFORMATION_REPORT.md',
    'docs/FRONTEND_VISUAL_AUDIT.md',
    'design/OMNISTOCK_VISUAL_REFERENCES/07_VISUAL_IMPLEMENTATION_DIRECTIVE.md',
    'design/OMNISTOCK_VISUAL_REFERENCES/FRONTEND_VISUAL_EXECUTION_PROMPT.md',
    'frontend/src/scenes/warehouse/Warehouse3D.tsx',
    'frontend/src/components/hud.tsx',
    'frontend/src/pages/Simulation2D.tsx',
    'frontend/src/pages/Simulation3D.tsx',
    'frontend/src/voice/scheduler.ts',
    'frontend/src/voice/tts.ts',
    'frontend/src/voice/prefs.ts',
    'frontend/src/stores/omni.tsx',
    'frontend/src/components/sound.tsx',
    'frontend/src/pages/Voice.tsx',
    'frontend/src/api/client.ts',
    'frontend/src/pages/Report.tsx',
    'frontend/src/voice/commentary.ts'
)

Write-Host "Project: $ProjectRoot" -ForegroundColor Cyan
Write-Host "Backup:  $Backup" -ForegroundColor Cyan

# Snapshot every source file before any modification.
foreach ($rel in $RelativeFiles) {
    $src = Join-Path $ProjectRoot $rel
    if (-not (Test-Path $src -PathType Leaf)) { throw "Required target file missing: $rel. No files have been changed." }
    $dst = Join-Path $Snapshot $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Copy-Item $src $dst -Force
}

# Snapshot optional files that this installer may create or replace.
$OptionalFiles = @(
    'backend/tests/test_omnistock_16x16.py',
    'MASTER_ENGINEERING_DIRECTIVE.md',
    'OMNISTOCK_VERIFICATION_PLAN.md',
    'README.md'
)
$CreatedOptional = @()
foreach ($rel in $OptionalFiles) {
    $src = Join-Path $ProjectRoot $rel
    if (Test-Path $src -PathType Leaf) {
        $dst = Join-Path $Snapshot $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item $src $dst -Force
    } else { $CreatedOptional += $rel }
}
$CreatedOptional | Set-Content (Join-Path $Backup 'created_optional_files.txt')

$VisualTarget = Join-Path $ProjectRoot 'OMNISTOCK_VISUAL_IMPLEMENTATION_PACK'
$CheckpointDir = Join-Path $ProjectRoot 'backend/data/checkpoints'
$LegacyCheckpointDir = Join-Path $Backup 'legacy_12x12_checkpoints'
$ResultsDir = Join-Path $ProjectRoot 'backend/results'
$LegacyResultsDir = Join-Path $Backup 'legacy_12x12_results'
$DistDir = Join-Path $ProjectRoot 'frontend/dist'
$DistBackup = Join-Path $Backup 'previous_frontend_dist'
$DistWasAbsent = Join-Path $Backup 'frontend_dist_was_absent.txt'
$LegacyPrototypeItems = @('agents.py', 'warehouse_env.py', 'train.py', 'server.py', 'web', 'models', 'results')
$LegacyPrototypeBackup = Join-Path $Backup 'legacy_9x7_prototype'

try {
# Archive the obsolete root-level 9x7 prototype so the repository exposes one active
# warehouse implementation only. It remains recoverable through the backup/rollback.
New-Item -ItemType Directory -Force -Path $LegacyPrototypeBackup | Out-Null
foreach ($rel in $LegacyPrototypeItems) {
    $src = Join-Path $ProjectRoot $rel
    if (Test-Path $src) { Move-Item -LiteralPath $src -Destination (Join-Path $LegacyPrototypeBackup (Split-Path $rel -Leaf)) }
}

# Preserve the currently served frontend bundle as well as source. A failed build
# must not leave a new dist bundle beside source files that were rolled back.
if (Test-Path $DistDir) {
    Copy-Item $DistDir $DistBackup -Recurse -Force
} else {
    'absent' | Set-Content $DistWasAbsent
}

# Preserve prior visual pack if the user already has one in the project.
if (Test-Path $VisualTarget) {
    $oldVisual = Join-Path $Backup 'previous_visual_pack'
    Move-Item $VisualTarget $oldVisual
}

# Old 12x12 checkpoints cannot be loaded by the new se-1.2 state encoder.
if (Test-Path $CheckpointDir) {
    $oldCheckpoints = Get-ChildItem $CheckpointDir -File | Where-Object { $_.Extension -in @('.npz', '.json') }
    if ($oldCheckpoints.Count -gt 0) {
        New-Item -ItemType Directory -Force -Path $LegacyCheckpointDir | Out-Null
        foreach ($f in $oldCheckpoints) { Move-Item $f.FullName (Join-Path $LegacyCheckpointDir $f.Name) }
    }
}

# Archive the old evaluation artifacts; they describe the 12x12 environment and must not appear as new results.
if (Test-Path $ResultsDir) {
    $oldResults = Get-ChildItem $ResultsDir -File | Where-Object { $_.Name -in @('evaluation.json', 'training_curves.json', 'summary.json') }
    if ($oldResults.Count -gt 0) {
        New-Item -ItemType Directory -Force -Path $LegacyResultsDir | Out-Null
        foreach ($f in $oldResults) { Move-Item $f.FullName (Join-Path $LegacyResultsDir $f.Name) }
    }
}

    & $Python.Source (Join-Path $PSScriptRoot 'PATCHES/apply_project_patches.py') --project-root $ProjectRoot
    if ($LASTEXITCODE -ne 0) { throw "First-stage patcher exited with code $LASTEXITCODE" }
    & $Python.Source (Join-Path $PSScriptRoot 'PATCHES/apply_post_patches.py') --project-root $ProjectRoot
    if ($LASTEXITCODE -ne 0) { throw "Second-stage patcher exited with code $LASTEXITCODE" }

    # Install the reference pack beside the source project. The robot image is explicitly labeled preserve-only.
    Copy-Item (Join-Path $PSScriptRoot 'OMNISTOCK_VISUAL_IMPLEMENTATION_PACK') $VisualTarget -Recurse -Force

    # Add the focused backend regression tests without replacing the repository's existing tests.
    $TestTarget = Join-Path $ProjectRoot 'backend/tests/test_omnistock_16x16.py'
    New-Item -ItemType Directory -Force -Path (Split-Path $TestTarget -Parent) | Out-Null
    Copy-Item (Join-Path $PSScriptRoot 'TESTS/test_omnistock_16x16.py') $TestTarget -Force

    # Copy the directive and verification guide so Claude Code can continue from the exact acceptance contract.
    Copy-Item (Join-Path $PSScriptRoot 'MASTER_ENGINEERING_DIRECTIVE.md') (Join-Path $ProjectRoot 'MASTER_ENGINEERING_DIRECTIVE.md') -Force
    Copy-Item (Join-Path $PSScriptRoot 'VERIFICATION_PLAN.md') (Join-Path $ProjectRoot 'OMNISTOCK_VERIFICATION_PLAN.md') -Force
    Copy-Item (Join-Path $PSScriptRoot 'README_ACTIVE.md') (Join-Path $ProjectRoot 'README.md') -Force

    if ($RunChecks) {
        Push-Location (Join-Path $ProjectRoot 'backend')
        try {
            & $Python.Source -m compileall -q app
            if ($LASTEXITCODE -ne 0) { throw "Backend compileall failed with code $LASTEXITCODE" }
            & $Python.Source -m pytest -q
            if ($LASTEXITCODE -ne 0) { throw "Backend pytest suite failed with code $LASTEXITCODE" }
        } finally { Pop-Location }

        & $Python.Source -m pytest -q (Join-Path $PSScriptRoot 'TESTS/test_patch_order.py')
        if ($LASTEXITCODE -ne 0) { throw "Patch-order regression test failed with code $LASTEXITCODE" }

        $NodeModules = Join-Path $ProjectRoot 'frontend/node_modules'
        if (-not (Test-Path $NodeModules)) { throw 'frontend/node_modules is missing. Run npm install in frontend, then rerun with -RunChecks.' }
        Push-Location (Join-Path $ProjectRoot 'frontend')
        try {
            npm run build
            if ($LASTEXITCODE -ne 0) { throw "Frontend build failed with code $LASTEXITCODE" }

            $SchedulerBuild = Join-Path $env:TEMP "omnistock_scheduler_$Stamp"
            New-Item -ItemType Directory -Force -Path $SchedulerBuild | Out-Null
            npx tsc --strict --target ES2022 --module commonjs --moduleResolution node --lib ES2022,DOM `
                --outDir $SchedulerBuild `
                (Join-Path $PSScriptRoot 'PATCHES/prefs.ts') `
                (Join-Path $PSScriptRoot 'PATCHES/scheduler.ts')
            if ($LASTEXITCODE -ne 0) { throw "OMNI scheduler TypeScript check failed with code $LASTEXITCODE" }
            node (Join-Path $PSScriptRoot 'TESTS/test_scheduler_runtime.cjs') $SchedulerBuild
            if ($LASTEXITCODE -ne 0) { throw "OMNI scheduler runtime test failed with code $LASTEXITCODE" }
        } finally { Pop-Location }
    }

    Write-Host ''
    Write-Host 'Applied checked patches: single 16x16 grid, se-1.2 integrity-checked checkpoints, serialized simulation controls, algorithm-correct online RL, gross battery accounting, path-planner comparison removal, single-source OMNI push-to-talk, and live All/Key/Critical/Off behavior.' -ForegroundColor Green
    Write-Host "Old checkpoints/results and the inactive root-level 9x7 prototype archived in: $Backup" -ForegroundColor Yellow
    Write-Host 'Robot model and delivery mechanism source files were not included in the patch allowlist.' -ForegroundColor Green
    Write-Host 'Important: MFCC + GMM-HMM recognition and its training/evaluation integration are not implemented by this patch; real labeled WAV samples and a tested pipeline are required before claiming Bonus 1. Independent cooperative agents and learned hierarchical RL still require complete training/evaluation integration; see the status file and acceptance plan.' -ForegroundColor Yellow
    Write-Host "Rollback command: .\ROLLBACK_OMNISTOCK_REPAIR.ps1 -ProjectRoot `"$ProjectRoot`" -BackupPath `"$Backup`""
} catch {
    Write-Host "Repair failed: $_" -ForegroundColor Red
    Write-Host 'Restoring the original source snapshot and archived result/checkpoint files...' -ForegroundColor Yellow
    # Restore every file captured in the snapshot, including optional files that
    # existed before the install and were replaced later (README / master directive).
    Get-ChildItem $Snapshot -File -Recurse | ForEach-Object {
        $rel = $_.FullName.Substring($Snapshot.Length).TrimStart('\','/')
        $dst = Join-Path $ProjectRoot $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item $_.FullName $dst -Force
    }
    if (Test-Path $LegacyCheckpointDir) {
        New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
        Get-ChildItem $LegacyCheckpointDir -File | ForEach-Object { Copy-Item $_.FullName (Join-Path $CheckpointDir $_.Name) -Force }
    }
    if (Test-Path $LegacyResultsDir) {
        New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
        Get-ChildItem $LegacyResultsDir -File | ForEach-Object { Copy-Item $_.FullName (Join-Path $ResultsDir $_.Name) -Force }
    }
    if (Test-Path $DistBackup) {
        if (Test-Path $DistDir) { Remove-Item $DistDir -Recurse -Force }
        Copy-Item $DistBackup $DistDir -Recurse -Force
    } elseif ((Test-Path $DistWasAbsent) -and (Test-Path $DistDir)) {
        Remove-Item $DistDir -Recurse -Force
    }
    if (Test-Path $LegacyPrototypeBackup) {
        Get-ChildItem $LegacyPrototypeBackup -Force | ForEach-Object {
            $dst = Join-Path $ProjectRoot $_.Name
            if (-not (Test-Path $dst)) { Copy-Item $_.FullName $ProjectRoot -Recurse -Force }
            else { Write-Warning "Could not auto-restore legacy item '$($_.Name)' because a new item already exists at the project root. The archived copy remains in $LegacyPrototypeBackup." }
        }
    }
    $CreatedList = Join-Path $Backup 'created_optional_files.txt'
    if (Test-Path $CreatedList) {
        Get-Content $CreatedList | ForEach-Object { $f = Join-Path $ProjectRoot $_; if (Test-Path $f) { Remove-Item $f -Force } }
    }
    $previousVisual = Join-Path $Backup 'previous_visual_pack'
    if (Test-Path $previousVisual) {
        if (Test-Path $VisualTarget) { Remove-Item $VisualTarget -Recurse -Force }
        Move-Item $previousVisual $VisualTarget
    } elseif (Test-Path $VisualTarget) { Remove-Item $VisualTarget -Recurse -Force }
    throw
}
