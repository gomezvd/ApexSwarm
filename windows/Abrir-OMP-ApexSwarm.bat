@echo off
chcp 65001 >nul
title Oh My Pi (OMP) · ApexSwarm (:18940)
set "CLIENTS_BIN=%LOCALAPPDATA%\ApexSwarm\clients\bin"
set "PATH=%CLIENTS_BIN%;%LOCALAPPDATA%\omp;%USERPROFILE%\.omp\bin;%USERPROFILE%\.local\bin;%PATH%"
set "PI_CODING_AGENT_DIR=%LOCALAPPDATA%\ApexSwarm\clients\omp"
set "OMP_CODING_AGENT_DIR=%LOCALAPPDATA%\ApexSwarm\clients\omp"
set "OPENAI_BASE_URL=http://127.0.0.1:18940/v1"
set "OPENAI_API_KEY=local"

where omp >nul 2>nul
if errorlevel 1 (
    echo [ApexSwarm] OMP no detectado. Instalando harness sin detener el stack...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_apexswarm_windows.ps1" -HarnessesOnly
    if errorlevel 1 (
        echo [ERROR] No se pudo instalar Oh My Pi (OMP).
        pause
        exit /b 1
    )
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_apexswarm_windows.ps1"
if errorlevel 1 (
    echo [ERROR] No se pudo iniciar el stack de ApexSwarm. Revisa %LOCALAPPDATA%\ApexSwarm\logs\
    pause
    exit /b 1
)

omp --model apex/apex-swarm-auto --smol apex/apex-swarm-fast --slow apex/apex-swarm-max --plan apex/apex-swarm-max %*
