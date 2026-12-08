@echo off
chcp 65001 >nul
title Pi Coding Agent · ApexSwarm (:18940)
set "CLIENTS_BIN=%LOCALAPPDATA%\ApexSwarm\clients\bin"
set "PATH=%CLIENTS_BIN%;%APPDATA%\npm;%USERPROFILE%\.local\bin;%PATH%"
set "PI_CODING_AGENT_DIR=%LOCALAPPDATA%\ApexSwarm\clients\pi"
set "OPENAI_BASE_URL=http://127.0.0.1:18940/v1"
set "OPENAI_API_KEY=local"

where pi >nul 2>nul
if errorlevel 1 (
    echo [ApexSwarm] Pi no detectado en PATH. Instalalo con: npm i -g @earendil-works/pi-coding-agent
    echo [ApexSwarm] Preconfigurando clients\pi\models.json para ApexSwarm :18940...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apexswarm_windows.ps1" -HarnessesOnly
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_apexswarm_windows.ps1"
if errorlevel 1 (
    echo [ERROR] No se pudo iniciar el stack de ApexSwarm. Revisa %LOCALAPPDATA%\ApexSwarm\logs\
    pause
    exit /b 1
)

pi --model apex/apex-swarm-auto %*
