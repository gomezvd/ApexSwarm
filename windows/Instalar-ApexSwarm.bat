@echo off
chcp 65001 >nul
title Instalar ApexSwarm Control v0.3.2 (Windows x64)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apexswarm_windows.ps1" -LaunchAfterInstall %*
if errorlevel 1 (
    echo.
    echo [ERROR] La instalacion encontro un problema. Revisa el mensaje anterior.
    pause
)
