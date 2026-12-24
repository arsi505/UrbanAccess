<#
.SYNOPSIS
    Verify the UrbanAccess Python environment, configuration, and tests.
#>
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Error ".venv not found. Run .\scripts\setup_env.ps1 first."
}

.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import urbanaccess; print('urbanaccess:', urbanaccess.__version__)"
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\pytest.exe
