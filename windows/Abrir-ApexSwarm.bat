@echo off
title ApexSwarm Control
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_apexswarm_windows.ps1" -OpenUI
if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo iniciar ApexSwarm. Revisa %LOCALAPPDATA%\ApexSwarm\logs\
    pause
)
