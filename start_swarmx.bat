@echo off
title SWARM-X Autonomous Rescue Digital Twin
cd /d "%~dp0"

set "PY_EXE=python"
if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"

echo [SWARM-X] Starting FastAPI Bridge on http://127.0.0.1:8000 ...
start "SWARM-X Bridge" cmd /k ""%PY_EXE%" -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000"

echo [SWARM-X] Waiting for server readiness...
powershell -NoProfile -Command "for ($i=0; $i -lt 25; $i++) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r) { exit 0 } } catch {}; Start-Sleep -Milliseconds 400 }"

start "" "http://127.0.0.1:8000/"
