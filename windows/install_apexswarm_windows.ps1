<#
.SYNOPSIS
    ApexSwarm Windows 10/11 x64 Installer (Strata-Inkling 0.1.71 + Optional Clover llama.cpp b12816).
.DESCRIPTION
    Auto-detects NVIDIA GPU (CUDA 12 / CUDA 13) or AMD Radeon (HIP), installs the latest
    ApexSwarm Control runtime + Strata-Inkling 0.1.71 (Inkling-2-Mini + DSpark + Vision),
    optionally adds Clover (Qwen3.6-35B-A3B MXFP4 via llama.cpp b12816) for Dual-Brain Hybrid mode,
    and creates a native Desktop shortcut opening Edge WebView2 (--app mode).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install_apexswarm_windows.ps1
    powershell -ExecutionPolicy Bypass -File .\install_apexswarm_windows.ps1 -WithClover
#>

param(
    [string]$InstallDir = "$env:LOCALAPPDATA\ApexSwarm",
    [switch]$WithClover,
    [switch]$WithDFlash2,
    [switch]$SkipModelDownload,
    [switch]$LaunchAfterInstall
)

$ErrorActionPreference = "Stop"
$BundleRoot = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path "$BundleRoot\inkling_lab\apex_server.py")) {
    $BundleRoot = $PSScriptRoot
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ApexSwarm Control para Windows — Instalador Automático" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Detect GPU / VRAM / CUDA driver
$gpuName = "Unknown GPU"
$computeCap = 0.0
$vramMiB = 0
$driverVer = 0.0
$gpuCount = 0
$gpuVendor = "nvidia"

$nv = & nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>$null
if ($LASTEXITCODE -eq 0 -and $nv) {
    $rows = @($nv -split "`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    $gpuCount = $rows.Count
    $p = $rows[0] -split ","
    $gpuName = $p[0].Trim()
    $computeCap = [double]($p[1].Trim())
    $vramMiB = [int][double]($p[2].Trim())
    $driverMajor = ($p[3].Trim() -split "\.")[0]
    $driverVer = [double]$driverMajor
    $gpuVendor = "nvidia"
} else {
    $gpuVendor = "amd_or_cpu"
    Write-Warning "No se detectó nvidia-smi. Se configurará respaldo Vulkan / llama.cpp (o instala drivers NVIDIA CUDA)."
}

$useCuda13 = ($gpuVendor -eq "nvidia" -and $computeCap -ge 12.0 -and $driverVer -ge 580)
$vramGB = [math]::Round($vramMiB / 1024.0, 1)
Write-Host "  GPU detectada: $gpuName (x$gpuCount · ${vramGB} GB VRAM · sm_$($computeCap.ToString('0.0').Replace('.','')) · driver $driverVer)" -ForegroundColor Green
Write-Host "  Destino:       $InstallDir" -ForegroundColor Gray

# 2. Check Python 3.10+
$pyExe = $null
foreach ($cand in @("py", "python", "python3")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) {
        $verOut = if ($cand -eq "py") { & py -3 --version 2>$null } else { & $cand --version 2>$null }
        if ($verOut -match "Python 3\.(\d+)" -and [int]$Matches[1] -ge 10) {
            $pyExe = $cand
            break
        }
    }
}
if (-not $pyExe) {
    Write-Host "[1/6] Python 3.10+ no encontrado. Intentando instalar Python 3.12 vía winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        & winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        $pyExe = "py"
    } else {
        throw "Instala Python 3.12 desde https://www.python.org/downloads/windows/ (marca 'Add Python to PATH') y vuelve a ejecutar."
    }
}

# 3. Create directory layout & copy latest ApexSwarm Layer 3 runtime
Write-Host "`n[2/6] Copiando runtime ApexSwarm (Capa 3)..." -ForegroundColor Yellow
$dirs = @(
    $InstallDir,
    "$InstallDir\app\inkling_lab",
    "$InstallDir\app\scripts",
    "$InstallDir\app\windows",
    "$InstallDir\engines\strata-inkling",
    "$InstallDir\engines\strata-control",
    "$InstallDir\engines\llamacpp",
    "$InstallDir\models\inkling-2-mini",
    "$InstallDir\models\inkling-tok-pack",
    "$InstallDir\models\clover-35b",
    "$InstallDir\logs",
    "$InstallDir\pids"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

Copy-Item "$BundleRoot\inkling_lab\apex_server.py" "$InstallDir\app\inkling_lab\" -Force
if (Test-Path "$BundleRoot\inkling_lab\web_ui.html") {
    Copy-Item "$BundleRoot\inkling_lab\web_ui.html" "$InstallDir\app\inkling_lab\" -Force
}
if (-not (Test-Path "$InstallDir\app\inkling_lab\__init__.py")) {
    "" | Set-Content "$InstallDir\app\inkling_lab\__init__.py" -Encoding UTF8
}
foreach ($sf in @("apex_swarm.py", "apex_sandbox.py", "apex_review.py", "apex_utils.py", "apex_verify_guards.py", "apex_brute_fuzzer.py", "swarm_code_utils.py")) {
    if (Test-Path "$BundleRoot\scripts\$sf") {
        Copy-Item "$BundleRoot\scripts\$sf" "$InstallDir\app\scripts\" -Force
    }
}
Copy-Item "$PSScriptRoot\*" "$InstallDir\app\windows\" -Recurse -Force

# 4. Create isolated Python venv
Write-Host "`n[3/6] Preparando entorno virtual Python..." -ForegroundColor Yellow
$venvPy = "$InstallDir\venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if ($pyExe -eq "py") { & py -3 -m venv "$InstallDir\venv" } else { & $pyExe -m venv "$InstallDir\venv" }
}
& $venvPy -m pip install --upgrade --quiet pip
& $venvPy -m pip install --quiet fastapi uvicorn aiohttp jinja2 markupsafe regex pyyaml tqdm pillow pypdf psutil

function Download-File {
    param([string]$Url, [string]$OutFile)
    if (Test-Path $OutFile) {
        Write-Host "  [ok] $(Split-Path -Leaf $OutFile)" -ForegroundColor DarkGray
        return
    }
    Write-Host "  [descargando] $(Split-Path -Leaf $OutFile)..." -ForegroundColor Green
    & curl.exe -fL --retry 3 -C - -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) { throw "Falló la descarga: $Url" }
}

# 5. Download prebuilt Windows CUDA engines (Strata-Inkling 0.1.71 + optional llama.cpp b12816)
Write-Host "`n[4/6] Descargando motor GPU precompilado..." -ForegroundColor Yellow
if ($gpuVendor -eq "nvidia") {
    $strataFlavor = if ($useCuda13) { "cuda-cuda13" } else { "cuda-cuda12" }
    $strataTgz = "$InstallDir\engines\strata-inkling-0.1.71-windows-x86_64-$strataFlavor.tar.gz"
    $controlZip = "$InstallDir\engines\strata-control-0.1.70-windows-x86_64.zip"

    Download-File "https://github.com/Niko1221/Strata/releases/download/v0.2.23/strata-inkling-0.1.71-windows-x86_64-$strataFlavor.tar.gz" $strataTgz
    Download-File "https://github.com/Niko1221/Strata/releases/download/v0.2.23/strata-control-0.1.70-windows-x86_64.zip" $controlZip

    & tar.exe -xzf $strataTgz -C "$InstallDir\engines\strata-inkling"
    Expand-Archive -Path $controlZip -DestinationPath "$InstallDir\engines\strata-control" -Force
}

if ($WithClover -or $gpuVendor -ne "nvidia") {
    $llamaCudaTag = if ($useCuda13) { "cuda-13.5" } else { "cuda-12.4" }
    if ($gpuVendor -eq "nvidia") {
        $llamaZip = "$InstallDir\engines\llama-b12816-bin-win-$llamaCudaTag-x64.zip"
        $cudartZip = "$InstallDir\engines\cudart-llama-bin-win-$llamaCudaTag-x64.zip"
        Download-File "https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-win-$llamaCudaTag-x64.zip" $llamaZip
        Download-File "https://github.com/ggml-org/llama.cpp/releases/download/b12816/cudart-llama-bin-win-$llamaCudaTag-x64.zip" $cudartZip
        Expand-Archive -Path $llamaZip -DestinationPath "$InstallDir\engines\llamacpp" -Force
        Expand-Archive -Path $cudartZip -DestinationPath "$InstallDir\engines\llamacpp" -Force
    } else {
        $llamaZip = "$InstallDir\engines\llama-b12816-bin-win-vulkan-x64.zip"
        Download-File "https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-win-vulkan-x64.zip" $llamaZip
        Expand-Archive -Path $llamaZip -DestinationPath "$InstallDir\engines\llamacpp" -Force
    }
}

# 6. Download Inkling-2-Mini weights automatically adapted to detected GPU VRAM (Strata 0.1.71 + DFlash 2)
#   - >= 22 GB VRAM : strata-engine/Inkling-2-Mini-Strata (SQv2-20.strata 19.37 GB lossless SF4+MX8, 8-16L, 803 tok/s 16L)
#   - 12..21 GB VRAM: strata-engine/Inkling-2-Mini-Strata (SQ-10.strata 10.47 GB native compact, 100% GPU on 12-16 GB, 689 tok/s 16L)
#   - < 12 GB VRAM  : ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF (Q2_K_XL 9.79 GB, Eco 2L, kv-offload on)
if (-not $SkipModelDownload) {
    $strataPackBase = "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/5623ceb47d7a01db827460ce1c23e7818a75661b"
    if ($vramGB -ge 22) {
        $ggufName = "Inkling-2-Mini-SQv2-20.strata"
        $ggufUrl = "$strataPackBase/$ggufName"
        $mmprojName = "Inkling-2-Mini-Vision-v2.strata"
        $mmprojUrl = "$strataPackBase/$mmprojName"
        $vramTier = ">=22 GB VRAM (Strata SQv2-20 lossless · 19.37 GB · 803 tok/s)"
    } elseif ($vramGB -ge 12) {
        $ggufName = "Inkling-2-Mini-SQ-10.strata"
        $ggufUrl = "$strataPackBase/$ggufName"
        $mmprojName = "Inkling-2-Mini-Vision-v2.strata"
        $mmprojUrl = "$strataPackBase/$mmprojName"
        $vramTier = "12-21 GB VRAM (Strata SQ-10 nativo · 10.47 GB · 689 tok/s)"
    } else {
        $ggufName = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        $ggufUrl = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/$ggufName"
        $mmprojName = "mmproj-Inkling-2-Mini-BF16.gguf"
        $mmprojUrl = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/$mmprojName"
        $vramTier = "<12 GB VRAM / Eco (GSQ-RCO Q2_K_XL · 9.79 GB)"
    }
    $installedGgufPath = "$InstallDir\models\inkling-2-mini\$ggufName"
    Write-Host "`n[5/6] Descargando Inkling-2-Mini adaptado a tu GPU: $vramTier..." -ForegroundColor Yellow
    Download-File $ggufUrl $installedGgufPath
    Download-File "https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/04ecd36faef74e696f0a7b6b3c119264442a6234/Inkling-2-Mini-DFlash2-mix.safetensors" "$InstallDir\models\inkling-2-mini\dflash2.safetensors"
    Download-File $mmprojUrl "$InstallDir\models\inkling-2-mini\$mmprojName"

    # Export tokenizer pack using strata-inkling.exe --export-tokenizer (or HF JSONs)
    $hfTokDir = "$InstallDir\models\inkling-hf-tok"
    New-Item -ItemType Directory -Force -Path $hfTokDir | Out-Null
    foreach ($tf in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "generation_config.json", "chat_template.jinja")) {
        try {
            Download-File "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/$tf" "$hfTokDir\$tf"
        } catch {
            if ($tf -eq "special_tokens_map.json") { "{}" | Set-Content "$hfTokDir\$tf" -Encoding UTF8 }
        }
    }
    $strataBin = Get-ChildItem -Path "$InstallDir\engines\strata-inkling" -Filter "strata-inkling.exe" -Recurse | Select-Object -First 1
    if ($strataBin) {
        & $strataBin.FullName --export-tokenizer $installedGgufPath "$InstallDir\models\inkling-tok-pack" 2>$null
    }

    if ($WithClover) {
        Write-Host "`n[5b/6] Descargando Clover (Qwen3.6-35B-A3B MXFP4_MOE) para modo Híbrido..." -ForegroundColor Yellow
        Download-File "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-MXFP4_MOE.gguf" "$InstallDir\models\clover-35b\Qwen3.6-35B-A3B-MXFP4_MOE.gguf"
        if ($WithDFlash2) {
            Download-File "https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/resolve/main/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf" "$InstallDir\models\clover-35b\Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf"
        }
    }
}

# 7. Create Desktop shortcut with ApexSwarm icon
Write-Host "`n[6/6] Creando acceso directo en el Escritorio..." -ForegroundColor Yellow
$desktop = [Environment]::GetFolderPath("Desktop")
$wsh = New-Object -ComObject WScript.Shell
$lnk = $wsh.CreateShortcut("$desktop\ApexSwarm Control.lnk")
$lnk.TargetPath = "$InstallDir\app\windows\Abrir-ApexSwarm.bat"
$lnk.WorkingDirectory = "$InstallDir\app"
if (Test-Path "$InstallDir\app\windows\ApexSwarmControl.ico") {
    $lnk.IconLocation = "$InstallDir\app\windows\ApexSwarmControl.ico"
}
$lnk.Description = "ApexSwarm Control — Enjambre IA Local"
$lnk.Save()

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  ¡Instalación completada!" -ForegroundColor Green
Write-Host "  Abre 'ApexSwarm Control' desde tu Escritorio o ejecuta:" -ForegroundColor Green
Write-Host "  $InstallDir\app\windows\Abrir-ApexSwarm.bat" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Green

if ($LaunchAfterInstall) {
    & "$InstallDir\app\windows\start_apexswarm_windows.ps1" -InstallDir $InstallDir -OpenUI
}
