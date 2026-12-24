[CmdletBinding()]
param(
    [ValidateSet("rooms_and_chokes", "open_multi_box")]
    [string]$Scenario = "rooms_and_chokes",
    [double]$SimRate = 20.0,
    [int]$MaxSteps = 1200,
    [double]$HalfSize = 4.0,
    [double]$Resolution = 0.05,
    [double]$CommsRadius = 2.5,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Headless,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = "C:\isaacsim\swarm-x"
$IsaacPython = "C:\isaacsim\python.bat"
$SimScript = Join-Path $ProjectRoot "sim\step2_swarm_10robots.py"
$BridgeUrl = "http://$BindHost`:$Port"

if (-not (Test-Path $IsaacPython)) {
    throw "Isaac Sim python.bat not found at: $IsaacPython"
}
if (-not (Test-Path $SimScript)) {
    throw "Simulation script not found at: $SimScript"
}

Set-Location $ProjectRoot

$BridgeOutLog = Join-Path $ProjectRoot "exports\bridge_stdout.log"
$BridgeErrLog = Join-Path $ProjectRoot "exports\bridge_stderr.log"
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "exports") | Out-Null

$bridgeProc = $null

try {
    Write-Host "[SWARM-X] Starting FastAPI bridge at $BridgeUrl ..." -ForegroundColor Cyan
    $bridgeArgs = @(
        "-m", "uvicorn", "bridge.server:app",
        "--host", $BindHost,
        "--port", "$Port"
    )
    $bridgeProc = Start-Process `
        -FilePath $IsaacPython `
        -ArgumentList $bridgeArgs `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput $BridgeOutLog `
        -RedirectStandardError $BridgeErrLog `
        -PassThru `
        -WindowStyle Minimized

    # Wait until /api/state responds or timeout after 15 seconds
    $ready = $false
    $deadline = (Get-Date).AddSeconds(15)
    while ((Get-Date) -lt $deadline) {
        if ($bridgeProc.HasExited) {
            $errText = if (Test-Path $BridgeErrLog) { Get-Content $BridgeErrLog -Raw } else { "" }
            throw "FastAPI bridge exited early (PID $($bridgeProc.Id)). Stderr:`n$errText"
        }
        try {
            $resp = Invoke-WebRequest -Uri "$BridgeUrl/api/state" -UseBasicParsing -TimeoutSec 1
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        }
        catch {
            Start-Sleep -Milliseconds 300
        }
    }

    if (-not $ready) {
        throw "Timed out waiting for FastAPI bridge at $BridgeUrl/api/state. Check $BridgeErrLog"
    }

    Write-Host "[SWARM-X] Bridge ready (PID $($bridgeProc.Id))." -ForegroundColor Green

    if (-not $NoBrowser) {
        Start-Process $BridgeUrl | Out-Null
    }

    $simArgs = @(
        $SimScript,
        "--scenario", $Scenario,
        "--sim-rate", "$SimRate",
        "--max-steps", "$MaxSteps",
        "--half-size", "$HalfSize",
        "--resolution", "$Resolution",
        "--comms-radius", "$CommsRadius",
        "--bridge-url", $BridgeUrl
    )
    if ($Headless) {
        $simArgs += "--headless"
    }

    Write-Host "[SWARM-X] Launching Isaac Sim 6.2.0 ($Scenario) ..." -ForegroundColor Cyan
    & $IsaacPython @simArgs
}
finally {
    if ($null -ne $bridgeProc -and -not $bridgeProc.HasExited) {
        Write-Host "[SWARM-X] Stopping FastAPI bridge (PID $($bridgeProc.Id)) ..." -ForegroundColor Yellow
        try {
            Stop-Process -Id $bridgeProc.Id -Force -ErrorAction SilentlyContinue
        }
        catch {
            # Ignore already-exited process errors
        }
    }
    Write-Host "[SWARM-X] Shutdown complete." -ForegroundColor Cyan
}