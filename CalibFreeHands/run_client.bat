@echo off
rem Double-click or run from a command prompt: starts run_client.ps1 even when scripts are blocked by the
rem execution policy (classroom computers often do that). Arguments are passed on, e.g.
rem   run_client.bat -Server 192.168.0.10 -Token abc123
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_client.ps1" %*
if errorlevel 1 pause
