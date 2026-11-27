@echo off
title Instalar ApexSwarm Control (Windows)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apexswarm_windows.ps1" -LaunchAfterInstall
if errorlevel 1 (
    echo.
    echo [ERROR] La instalacion encontro un problema. Revisa el mensaje anterior.
    pause
)
