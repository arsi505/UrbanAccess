<#
.SYNOPSIS
    Set up the UrbanAccess Python 3.11 virtual environment on Windows.
#>
$ErrorActionPreference = "Stop"

$Py311 = py -3.11 -c "import sys; print(sys.executable)" 2>$null
if (-not $Py311) {
    Write-Error "Python 3.11 was not found via 'py -3.11'. Please install Python 3.11."
}

if (-not (Test-Path ".venv")) {
    & $Py311 -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Write-Host "Environment setup complete. Run .\scripts\verify_env.ps1 to verify."
