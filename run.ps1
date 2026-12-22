<#
.SYNOPSIS
    Launch the Market Regime Dashboard reproducibly.

.DESCRIPTION
    Run from the repository root. Creates a project-local .venv, installs the
    exact versions pinned in requirements-lock.txt, and starts the app with
    that interpreter. Later runs reuse the same environment.

.PARAMETER SkipInstall
    Skip the dependency check and launch with the existing .venv.

.PARAMETER Recreate
    Delete .venv and rebuild it from scratch.

.EXAMPLE
    .\run.ps1
.EXAMPLE
    .\run.ps1 -SkipInstall
#>
[CmdletBinding()]
param(
    [switch]$SkipInstall,
    [switch]$Recreate
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RepoRoot '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$StampFile = Join-Path $VenvDir '.deps-stamp'
$LockFile = Join-Path $RepoRoot 'requirements-lock.txt'
$PyTag = '3.15'

function Find-SystemPython {
    $python = Get-Command 'python' -ErrorAction SilentlyContinue
    if ($python) {
        $ver = & $python.Source -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver) {
            return @{ Exe = $python.Source; Prefix = @(); Version = $ver.Trim() }
        }
    }
    $py = Get-Command 'py' -ErrorAction SilentlyContinue
    if ($py) {
        foreach ($prefix in @(@('-3.15'), @('-3'))) {
            $ver = & $py.Source @prefix -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                return @{ Exe = $py.Source; Prefix = $prefix; Version = $ver.Trim() }
            }
        }
    }
    return $null
}

# 1. Project-local virtual environment (git-ignored).
$needsVenv = $Recreate -or -not (Test-Path -LiteralPath $VenvPython)
if ($needsVenv) {
    if (Test-Path -LiteralPath $VenvDir) {
        Write-Host 'Removing old .venv...' -ForegroundColor Yellow
        Remove-Item -LiteralPath $VenvDir -Recurse -Force
    }
    $sys = Find-SystemPython
    if (-not $sys) {
        throw 'Python 3.10+ was not found on PATH. Install Python, then re-run.'
    }
    Write-Host "Creating .venv with Python $($sys.Version)..." -ForegroundColor Cyan
    if ($sys.Version -ne $PyTag) {
        Write-Host "Note: the lock file was generated with Python $PyTag; you have $($sys.Version)." -ForegroundColor Yellow
    }
    if ($sys.Prefix.Count -gt 0) {
        & $sys.Exe @($sys.Prefix) -m venv $VenvDir
    } else {
        & $sys.Exe -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
    if (Test-Path -LiteralPath $StampFile) {
        Remove-Item -LiteralPath $StampFile -Force
    }
}

# 2. Install exact pinned dependencies when needed.
$lockHash = (Get-FileHash -LiteralPath $LockFile -Algorithm SHA256).Hash
$needDeps = $true
if (-not $Recreate -and (Test-Path -LiteralPath $StampFile)) {
    $stamp = Get-Content -LiteralPath $StampFile -Raw -ErrorAction SilentlyContinue
    if ($stamp -and $stamp.Trim() -eq $lockHash) { $needDeps = $false }
}
if ($SkipInstall) { $needDeps = $false }

if ($needDeps) {
    Write-Host 'Installing pinned dependencies from requirements-lock.txt...' -ForegroundColor Cyan
    & $VenvPython -m pip install --disable-pip-version-check --quiet -r $LockFile
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    Set-Content -LiteralPath $StampFile -Value $lockHash -NoNewline
}

# 3. Start the app from the repository root.
Push-Location -LiteralPath $RepoRoot
try {
    & $VenvPython app.py
} finally {
    Pop-Location
}
