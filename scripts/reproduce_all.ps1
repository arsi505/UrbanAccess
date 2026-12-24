<#
.SYNOPSIS
    End-to-end Windows reproduction pipeline for UrbanAccess (D01 through D10).
.DESCRIPTION
    Reproduces the complete UrbanAccess research pipeline in an isolated output
    workspace without modifying the original repository outputs.
#>
param(
    [string]$SourceRepoDir = (Split-Path -Parent $PSScriptRoot),
    [string]$SourceDataDir = "",
    [string]$OutputWorkspace = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "UrbanAccess_D10_Verification"),
    [switch]$SkipEnvSetup,
    [ValidateSet("D01","D02","D03","D04","D05","D06","D07","D08","D09","D10")]
    [string]$StartPhase = "D01"
)

$ErrorActionPreference = "Stop"

if (-not $SourceDataDir) {
    $SourceDataDir = Join-Path $SourceRepoDir "data\raw"
}

$ResolvedSource = (Resolve-Path $SourceRepoDir).Path
if (Test-Path $OutputWorkspace) {
    $ResolvedOutput = (Resolve-Path $OutputWorkspace).Path
    if ($ResolvedOutput -eq $ResolvedSource) {
        Write-Error "OutputWorkspace must not equal SourceRepoDir ($ResolvedSource) to prevent overwriting original artifacts."
        exit 1
    }
}

# Verify raw inputs exist
foreach ($req in @("access.zip", "access_metrics.csv")) {
    $p = Join-Path $SourceDataDir $req
    if (-not (Test-Path $p)) {
        Write-Error "Required raw input file missing: $p"
        exit 1
    }
}

$PhaseOrder = @("D01","D02","D03","D04","D05","D06","D07","D08","D09","D10")
$StartIdx = [array]::IndexOf($PhaseOrder, $StartPhase)

if (-not (Test-Path $OutputWorkspace)) {
    Write-Host "Initializing isolated workspace at $OutputWorkspace ..."
    New-Item -ItemType Directory -Path $OutputWorkspace | Out-Null
    foreach ($dir in @("src","configs","scripts","experiments","tests","preliminary","docs")) {
        $srcSub = Join-Path $ResolvedSource $dir
        if (Test-Path $srcSub) {
            Copy-Item -Path $srcSub -Destination (Join-Path $OutputWorkspace $dir) -Recurse
        }
    }
    foreach ($sub in @("data\raw","data\interim","data\processed","data\manifests","results\audits","results\metrics","results\tables","results\figures","results\logs","results\statistics")) {
        New-Item -ItemType Directory -Path (Join-Path $OutputWorkspace $sub) -Force | Out-Null
    }
    Copy-Item -Path (Join-Path $SourceDataDir "*") -Destination (Join-Path $OutputWorkspace "data\raw") -Recurse
    foreach ($f in @("pyproject.toml","requirements.txt","requirements.lock","README.md",".gitignore")) {
        $fp = Join-Path $ResolvedSource $f
        if (Test-Path $fp) { Copy-Item -Path $fp -Destination (Join-Path $OutputWorkspace $f) }
    }
}

$VenvPy = Join-Path $OutputWorkspace ".venv\Scripts\python.exe"
if (-not $SkipEnvSetup) {
    if (-not (Test-Path $VenvPy)) {
        Write-Host "Creating clean Python 3.11 virtual environment..."
        & py -3.11 -m venv (Join-Path $OutputWorkspace ".venv")
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.11 venv." }
    }
    & $VenvPy -m pip install --upgrade pip setuptools wheel
    & $VenvPy -m pip install -r (Join-Path $OutputWorkspace "requirements.lock")
    & $VenvPy -m pip install --no-deps -e $OutputWorkspace
    & $VenvPy -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed." }
}

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment python not found at $VenvPy"
    exit 1
}

Push-Location $OutputWorkspace
try {
    $Steps = @(
        @{ Phase="D01"; Script="scripts\run_d01_audit.py"; Args=@() },
        @{ Phase="D02"; Script="scripts\run_d02_preprocessing.py"; Args=@() },
        @{ Phase="D03"; Script="scripts\run_d03_verification.py"; Args=@() },
        @{ Phase="D04"; Script="scripts\run_d04_verification.py"; Args=@() },
        @{ Phase="D05"; Script="scripts\run_d05_verification.py"; Args=@() },
        @{ Phase="D06"; Script="scripts\run_d06_reproduction.py"; Args=@() },
        @{ Phase="D07"; Script="scripts\run_d07_experiments.py"; Args=@() },
        @{ Phase="D08"; Script="scripts\run_d08_analysis.py"; Args=@() },
        @{ Phase="D09"; Script="scripts\run_d09_visualization.py"; Args=@("--skip-source-recheck") }
    )

    foreach ($s in $Steps) {
        $idx = [array]::IndexOf($PhaseOrder, $s.Phase)
        if ($idx -lt $StartIdx) { continue }
        Write-Host "=== Running $($s.Phase): $($s.Script) ==="
        & $VenvPy $s.Script @($s.Args)
        if ($LASTEXITCODE -ne 0) {
            throw "Phase $($s.Phase) failed with exit code $LASTEXITCODE"
        }
    }

    if ($StartIdx -le [array]::IndexOf($PhaseOrder, "D10")) {
        Write-Host "=== Running D10 Verification & Reconciliation ==="
        & $VenvPy (Join-Path $ResolvedSource "scripts\run_d10_verification.py") `
            --original-root $ResolvedSource `
            --isolated-root $OutputWorkspace `
            --isolated-python $VenvPy
        if ($LASTEXITCODE -ne 0) {
            throw "Phase D10 verification failed with exit code $LASTEXITCODE"
        }
    }
    Write-Host "Full UrbanAccess reproduction pipeline completed successfully."
}
finally {
    Pop-Location
}
