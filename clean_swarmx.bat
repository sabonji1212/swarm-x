@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================
echo   SWARM-X Safe Auto-Cleaner (Keeps Code ^& SQLite DB)
echo ========================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = Get-Location; " ^
  "$before = (Get-ChildItem -Path $root -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum; " ^
  "Write-Host ('[1/5] Removing Python __pycache__ and .pyc/.pyo caches...'); " ^
  "Get-ChildItem -Path $root -Recurse -Directory -Force -Filter '__pycache__' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue; " ^
  "Get-ChildItem -Path $root -Recurse -File -Force -Include '*.pyc','*.pyo' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue; " ^
  "Write-Host ('[2/5] Clearing temporary render frames, textures & logs...'); " ^
  "foreach ($d in @('exports\cinematic_frames','exports\cinema_textures','exports\synthetic_dataset','exports\yolo_batch','exports\yolo_runs')) { if (Test-Path $d) { Remove-Item -Path $d -Recurse -Force -ErrorAction SilentlyContinue } }; " ^
  "Get-ChildItem -Path 'exports' -Directory -Filter 'dataset_*' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue; " ^
  "Get-ChildItem -Path 'exports' -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'test_*' -or $_.Extension -in @('.log','.tmp') -or $_.Name -eq 'cinematic_progress.json' } | Remove-Item -Force -ErrorAction SilentlyContinue; " ^
  "Write-Host ('[3/5] Pruning old mission recordings (keeping newest 1 .swarmx.json)...'); " ^
  "Get-ChildItem -Path 'exports' -File -Filter '*.swarmx.json' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -Skip 1 | Remove-Item -Force -ErrorAction SilentlyContinue; " ^
  "Write-Host ('[4/5] Pruning old videos, pointclouds & report exports (keeping newest 1 MP4)...'); " ^
  "Get-ChildItem -Path 'exports' -File -Filter '*.mp4' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -Skip 1 | Remove-Item -Force -ErrorAction SilentlyContinue; " ^
  "Get-ChildItem -Path 'exports' -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @('.ply','.csv','.png','.jpg','.html','.obj') } | Remove-Item -Force -ErrorAction SilentlyContinue; " ^
  "Write-Host ('[5/5] Calculating space reclaimed (swarmx.db ^& all source code untouched)...'); " ^
  "$after = (Get-ChildItem -Path $root -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum; " ^
  "$freed = [math]::Round(($before - $after) / 1MB, 2); " ^
  "$nowMB = [math]::Round($after / 1MB, 2); " ^
  "Write-Host (''); " ^
  "Write-Host ('DONE! Freed: ' + $freed + ' MB | Workspace size now: ' + $nowMB + ' MB') -ForegroundColor Green"

echo.
pause
