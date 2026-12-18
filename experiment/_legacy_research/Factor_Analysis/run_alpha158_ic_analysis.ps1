
# ============================================================
# ALPHA158 IC DEEP ANALYSIS
# PowerShell Launcher
# Python 3.12
# Encoding: UTF-8
# ============================================================

$ErrorActionPreference = "Stop"

# ============================================================
# 1. UTF-8 Encoding
# ============================================================

$Utf8 = New-Object System.Text.UTF8Encoding($false)

[Console]::InputEncoding = $Utf8
[Console]::OutputEncoding = $Utf8
$OutputEncoding = $Utf8

# ============================================================
# 2. Project Configuration
# ============================================================

$Project = Join-Path $HOME "Desktop\AKShare_Quant"

$PythonVersion = "3.12"
$PythonCommand = "py"

$AnalysisDir = Join-Path $Project `
    "Research\Factor_Analysis"

$PythonScript = Join-Path $AnalysisDir `
    "alpha158_ic_deep_analysis.py"

$InputDir = Join-Path $Project `
    "Research\FactorMining\Alpha158_First_Round\Single_Factor_Analysis"

$OutputDir = Join-Path $AnalysisDir `
    "Alpha158_IC_Deep_Analysis"

# ============================================================
# 3. Display Configuration
# ============================================================

Clear-Host

Write-Host ""
Write-Host "====================================================" -ForegroundColor Cyan
Write-Host "           ALPHA158 IC DEEP ANALYSIS" -ForegroundColor Cyan
Write-Host "====================================================" -ForegroundColor Cyan

Write-Host ""
Write-Host "[CONFIGURATION]" -ForegroundColor Yellow

Write-Host "Project     : $Project"
Write-Host "Python      : $PythonVersion"
Write-Host "Script      : $PythonScript"
Write-Host "Input       : $InputDir"
Write-Host "Output      : $OutputDir"

Write-Host ""

# ============================================================
# 4. Check Project Directory
# ============================================================

Write-Host "[1/6] Checking project directory..." -ForegroundColor Yellow

if (!(Test-Path -LiteralPath $Project -PathType Container)) {
    throw "Project directory not found: $Project"
}

Write-Host "Project directory OK." -ForegroundColor Green

# ============================================================
# 5. Check Python Script
# ============================================================

Write-Host ""
Write-Host "[2/6] Checking Python script..." -ForegroundColor Yellow

if (!(Test-Path -LiteralPath $PythonScript -PathType Leaf)) {
    throw "Python script not found: $PythonScript"
}

Write-Host "Python script OK." -ForegroundColor Green

# ============================================================
# 6. Check Input Files
# ============================================================

Write-Host ""
Write-Host "[3/6] Checking IC analysis data..." -ForegroundColor Yellow

$RequiredFiles = @(
    "daily_ic.csv",
    "daily_rank_ic.csv",
    "annual_factor_ic.csv",
    "daily_factor_valid_counts.csv",
    "factor_correlation.csv"
)

foreach ($File in $RequiredFiles) {

    $FilePath = Join-Path $InputDir $File

    if (!(Test-Path -LiteralPath $FilePath -PathType Leaf)) {
        throw "Required input file missing: $FilePath"
    }

    $Size = (Get-Item -LiteralPath $FilePath).Length / 1KB

    Write-Host ("  [OK] {0} ({1:N1} KB)" -f $File, $Size) `
        -ForegroundColor Green
}

# ============================================================
# 7. Check Python 3.12
# ============================================================

Write-Host ""
Write-Host "[4/6] Checking Python 3.12 environment..." -ForegroundColor Yellow

$PythonExe = Get-Command $PythonCommand -ErrorAction SilentlyContinue

if (!$PythonExe) {
    throw "Python Launcher 'py' not found."
}

& $PythonCommand -3.12 --version

if ($LASTEXITCODE -ne 0) {
    throw "Python 3.12 is unavailable."
}

Write-Host "Python 3.12 OK." -ForegroundColor Green

# ============================================================
# 8. Prepare Output Directory
# ============================================================

Write-Host ""
Write-Host "[5/6] Preparing output directory..." -ForegroundColor Yellow

if (!(Test-Path -LiteralPath $OutputDir)) {

    New-Item -ItemType Directory `
        -Path $OutputDir `
        -Force | Out-Null

}

Write-Host "Output directory ready." -ForegroundColor Green

# ============================================================
# 9. Run Python Analysis
# ============================================================

Write-Host ""
Write-Host "[6/6] Starting Alpha158 IC analysis..." -ForegroundColor Yellow

Write-Host ""
Write-Host "====================================================" -ForegroundColor Cyan
Write-Host "                ANALYSIS RUNNING" -ForegroundColor Cyan
Write-Host "====================================================" -ForegroundColor Cyan
Write-Host ""

$StartTime = Get-Date

Push-Location $AnalysisDir

try {

    & $PythonCommand -3.12 $PythonScript `
        --input-dir $InputDir `
        --output-dir $OutputDir

    $ExitCode = $LASTEXITCODE

}
finally {

    Pop-Location

}

$EndTime = Get-Date
$Duration = $EndTime - $StartTime

# ============================================================
# 10. Execution Result
# ============================================================

Write-Host ""

if ($ExitCode -ne 0) {

    Write-Host "====================================================" -ForegroundColor Red
    Write-Host "                ANALYSIS FAILED" -ForegroundColor Red
    Write-Host "====================================================" -ForegroundColor Red

    Write-Host "Exit Code: $ExitCode"
    Write-Host "Duration : $($Duration.ToString())"

    throw "Python analysis failed."

}

Write-Host "====================================================" -ForegroundColor Green
Write-Host "             ANALYSIS COMPLETED" -ForegroundColor Green
Write-Host "====================================================" -ForegroundColor Green

Write-Host ""
Write-Host "Duration : $($Duration.ToString())"
Write-Host "Results  : $OutputDir"

# ============================================================
# 11. List Output Files
# ============================================================

Write-Host ""
Write-Host "Generated Files:" -ForegroundColor Yellow

Get-ChildItem -LiteralPath $OutputDir -File |
Sort-Object Name |
ForEach-Object {

    Write-Host (
        "  {0,-45} {1,10:N1} KB" -f
        $_.Name,
        ($_.Length / 1KB)
    ) -ForegroundColor Gray

}

# ============================================================
# 12. Open Output Directory
# ============================================================

Write-Host ""
Write-Host "Opening output directory..." -ForegroundColor Cyan

Invoke-Item -LiteralPath $OutputDir

Write-Host ""
Write-Host "All tasks completed successfully." -ForegroundColor Green
