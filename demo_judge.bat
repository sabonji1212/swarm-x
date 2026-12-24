@echo off
title SWARM-X — 1-Click Judge & Demo Launcher
cd /d "%~dp0"

echo ============================================================
echo   SWARM-X  ^|  Autonomous Search ^& Rescue Digital Twin
echo   Zero-Cost Local Edge GenAI + NVIDIA Isaac Sim 6.2.0
echo ============================================================
echo.
echo   [1] Web Mission Control + 1-Click Showcase Demo (No GPU required)
echo   [2] Web + NVIDIA Isaac Sim 3D (Ultra RTX 5060 Ti Mode)
echo   [3] Web + NVIDIA Isaac Sim 3D (PhysX Rigid-Body + 3D LiDAR)
echo   [4] Web + NVIDIA Isaac Sim 3D (Simple / Potato PC Mode)
echo.
set /p MODE="Select launch mode [1-4, default 1]: "
if "%MODE%"=="" set MODE=1

set "PY_EXE=python"
if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
set "ISAAC_PY=C:\isaacsim\python.bat"
if defined SWARMX_ISAAC_ROOT set "ISAAC_PY=%SWARMX_ISAAC_ROOT%\python.bat"

echo.
echo Starting SWARM-X FastAPI Telemetry ^& Simulation Bridge...
start "SWARM-X Bridge" cmd /k ""%PY_EXE%" -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000"

echo Waiting for http://127.0.0.1:8000/api/health ...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r) { Write-Host 'SWARM-X Bridge Ready!' -ForegroundColor Green; exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; Write-Host 'Timed out waiting for bridge.' -ForegroundColor Yellow"

start "" "http://127.0.0.1:8000/"

if "%MODE%"=="1" (
    echo Launching 1-Click 3-Floor Rescue Showcase Demo...
    powershell -NoProfile -Command "try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/demo/launch' | Out-Null } catch {}"
)
if "%MODE%"=="2" (
    echo Launching NVIDIA Isaac Sim 3D (Ultra RTX 5060 Ti)...
    start "SWARM-X Isaac 3D Ultra" cmd /c "set SWARMX_QUALITY_MODE=ultra && "%ISAAC_PY%" "%~dp0run_isaac_3d.py""
)
if "%MODE%"=="3" (
    echo Launching NVIDIA Isaac Sim 3D (PhysX + 3D LiDAR)...
    start "SWARM-X Isaac PhysX" cmd /c ""%ISAAC_PY%" "%~dp0run_isaac_physx.py""
)
if "%MODE%"=="4" (
    echo Launching NVIDIA Isaac Sim 3D (Simple Mode)...
    start "SWARM-X Isaac 3D Simple" cmd /c "set SWARMX_QUALITY_MODE=simple && "%ISAAC_PY%" "%~dp0run_isaac_3d.py""
)

echo.
echo SWARM-X Live Operations:  http://127.0.0.1:8000/
echo Arena Studio (3 Modes):   http://127.0.0.1:8000/map-builder
echo Analytics ^& Replay Lab:   http://127.0.0.1:8000/analytics
echo Mobile Commander:         http://127.0.0.1:8000/mobile
pause
