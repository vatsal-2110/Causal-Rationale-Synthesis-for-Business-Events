# PowerShell script to run the query simulation pipeline in order
# Usage: .\run_pipeline.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Starting Query Simulation Pipeline" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is available
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Python found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Error: Python is not installed or not in PATH" -ForegroundColor Red
    exit 1
}

# Change to the script directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# Step 1: Run span_flow_extraction.py
Write-Host ""
Write-Host "Step 1/4: Running span_flow_extraction.py..." -ForegroundColor Yellow
Write-Host "----------------------------------------" -ForegroundColor Yellow
try {
    python "1.span_flow_extraction.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "✗ Step 1 failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    Write-Host "✓ Step 1 completed successfully" -ForegroundColor Green
} catch {
    Write-Host "✗ Error running step 1: $_" -ForegroundColor Red
    exit 1
}

# Step 2: Run top_10.py
Write-Host ""
Write-Host "Step 2/4: Running top_10.py..." -ForegroundColor Yellow
Write-Host "----------------------------------------" -ForegroundColor Yellow
try {
    python "2.top_10.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "✗ Step 2 failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    Write-Host "✓ Step 2 completed successfully" -ForegroundColor Green
} catch {
    Write-Host "✗ Error running step 2: $_" -ForegroundColor Red
    exit 1
}

# Step 3: Run generatequeries.py
Write-Host ""
Write-Host "Step 3/4: Running generatequeries.py..." -ForegroundColor Yellow
Write-Host "----------------------------------------" -ForegroundColor Yellow
try {
    python "3.generatequeries.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "✗ Step 3 failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    Write-Host "✓ Step 3 completed successfully" -ForegroundColor Green
} catch {
    Write-Host "✗ Error running step 3: $_" -ForegroundColor Red
    exit 1
}

# Step 4: Run create_csv.py
Write-Host ""
Write-Host "Step 4/4: Running create_csv.py..." -ForegroundColor Yellow
Write-Host "----------------------------------------" -ForegroundColor Yellow
try {
    python "4.create_csv.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "✗ Step 4 failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    Write-Host "✓ Step 4 completed successfully" -ForegroundColor Green
} catch {
    Write-Host "✗ Error running step 4: $_" -ForegroundColor Red
    exit 1
}

# Final summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Pipeline completed successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Output files generated:" -ForegroundColor Cyan
Write-Host "  - aggregated_output.json" -ForegroundColor White
Write-Host "  - top_10_sequences.json" -ForegroundColor White
Write-Host "  - generated_queries_single_domain.json" -ForegroundColor White
Write-Host "  - queries.csv" -ForegroundColor White
Write-Host ""

