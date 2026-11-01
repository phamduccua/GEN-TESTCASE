@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\chay_prune.ps1" %*
pause
