[CmdletBinding()]
param(
    [int]$MlflowTimeoutSeconds = 180
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ComposeFile = "docker/docker-compose.yml"

Push-Location $RepoRoot
try {
    if (-not (Test-Path ".env")) {
        Copy-Item ".env.example" ".env"
        throw "Created .env from .env.example. Replace all 'replace-with-' values, then run this script again."
    }

    $envContent = Get-Content ".env" -Raw
    if ($envContent -match "replace-with-") {
        throw "The .env file still contains placeholder credentials. Replace them before running the demo."
    }

    function Invoke-Compose {
        param([string[]]$ComposeArgs)
        & docker compose -f $ComposeFile @ComposeArgs
        if ($LASTEXITCODE -ne 0) {
            throw "docker compose failed: $($ComposeArgs -join ' ')"
        }
    }

    Write-Host "Starting API, MLflow, Prometheus, and Grafana..." -ForegroundColor Cyan
    Invoke-Compose @("--profile", "core", "up", "-d", "--build")

    Write-Host "Waiting for MLflow health..." -ForegroundColor Cyan
    $deadline = (Get-Date).AddSeconds($MlflowTimeoutSeconds)
    $mlflowReady = $false
    while ((Get-Date) -lt $deadline) {
        try {
            $null = Invoke-RestMethod -Uri "http://localhost:5000/health" -TimeoutSec 5
            $mlflowReady = $true
            break
        } catch {
            Start-Sleep -Seconds 5
        }
    }
    if (-not $mlflowReady) {
        throw "MLflow did not become healthy within $MlflowTimeoutSeconds seconds. Inspect: docker compose -f $ComposeFile logs mlflow"
    }

    Write-Host "Waiting for the API container..." -ForegroundColor Cyan
    $apiDeadline = (Get-Date).AddSeconds(120)
    $apiReady = $false
    while ((Get-Date) -lt $apiDeadline) {
        try {
            $null = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 5
            $apiReady = $true
            break
        } catch {
            Start-Sleep -Seconds 4
        }
    }
    if (-not $apiReady) {
        throw "API did not become reachable. Inspect: docker compose -f $ComposeFile logs api"
    }

    Write-Host "Training credit-g model in the Python 3.10 container..." -ForegroundColor Cyan
    Invoke-Compose @("--profile", "training", "run", "--build", "--rm", "trainer")

    Write-Host "Reloading API model..." -ForegroundColor Cyan
    $reload = Invoke-RestMethod -Method Post -Uri "http://localhost:8000/model/reload" -TimeoutSec 30
    if ($reload.status -ne "success") {
        throw "API model reload did not report success."
    }

    Write-Host "Checking API readiness..." -ForegroundColor Cyan
    $health = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 15
    if (-not $health.model_loaded) {
        throw "API is reachable but no model is loaded."
    }

    $features = @{
        checking_status = "0<=X<200"
        duration = 18
        credit_history = "delayed previously"
        purpose = "business"
        credit_amount = 2427
        savings_status = "<100"
        employment = "1<=X<4"
        installment_commitment = 4
        personal_status = "male single"
        other_parties = "none"
        residence_since = 2
        property_magnitude = "car"
        age = 35
        other_payment_plans = "none"
        housing = "own"
        existing_credits = 1
        job = "skilled"
        num_dependents = 1
        own_telephone = "yes"
        foreign_worker = "yes"
    }
    $prediction = Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body (@{ features = $features } | ConvertTo-Json -Depth 5) -TimeoutSec 30
    if ($null -eq $prediction.prediction) {
        throw "Prediction endpoint returned no prediction."
    }

    Write-Host ""
    Write-Host "Demo completed successfully." -ForegroundColor Green
    Write-Host "API:        http://localhost:8000/docs"
    Write-Host "Model info: http://localhost:8000/model/info"
    Write-Host "MLflow:     http://localhost:5000"
    Write-Host "Prometheus: http://localhost:9090"
    Write-Host "Grafana:    http://localhost:3000"
    Write-Host ("Prediction: {0}" -f $prediction.prediction)
}
finally {
    Pop-Location
}
