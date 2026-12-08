@echo off
chcp 65001 >nul
title ApexSwarm Control v0.3.2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_apexswarm_windows.ps1" -OpenUI -WaitForUI %*
if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo iniciar ApexSwarm. Revisa %LOCALAPPDATA%\ApexSwarm\logs\
    pause
)
