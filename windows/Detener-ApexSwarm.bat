@echo off
chcp 65001 >nul
title Detener ApexSwarm Control
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_apexswarm_windows.ps1" %*
