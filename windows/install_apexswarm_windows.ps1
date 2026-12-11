<#
.SYNOPSIS
    ApexSwarm Control v0.6.0 - Windows 10/11 x64 Installer (Strata-Inkling 0.1.71 + llama.cpp Vulkan/CUDA + Harnesses).
.DESCRIPTION
    Auto-detects NVIDIA GPU (CUDA 12 / CUDA 13) or AMD/Intel/CPU (Vulkan llama.cpp), installs the complete
    ApexSwarm Layer 3 runtime (ALL inkling_lab/*.py, web_ui.html, ALL scripts/*.py, assets/photon_jev & assets/webgl),
    persists detected hardware engine config in %LOCALAPPDATA%\ApexSwarm\config.json, configures OpenCode 2 / OMP / Pi,
    and creates Desktop & Start Menu shortcuts pointing to native ApexSwarm Control.exe (with .bat fallback).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install_apexswarm_windows.ps1
    powershell -ExecutionPolicy Bypass -File .\install_apexswarm_windows.ps1 -WithClover
    powershell -ExecutionPolicy Bypass -File .\install_apexswarm_windows.ps1 -HarnessesOnly
#>

param(
    [string]$InstallDir = "$env:LOCALAPPDATA\ApexSwarm",
    [switch]$WithClover,
    [switch]$WithDFlash2,
    [switch]$SkipModelDownload,
    [switch]$LaunchAfterInstall,
    [switch]$HarnessesOnly
)

$ErrorActionPreference = "Stop"
$BundleRoot = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path "$BundleRoot\inkling_lab\apex_server.py")) {
    $BundleRoot = $PSScriptRoot
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ApexSwarm Control v0.6.0 (Windows x64) - Instalador" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Helper: find Python 3.10+
function Find-Python310 {
    foreach ($cand in @("py", "python", "python3")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            $verOut = if ($cand -eq "py") { & py -3 --version 2>$null } else { & $cand --version 2>$null }
            if ($LASTEXITCODE -eq 0 -and $verOut -match "Python 3\.(\d+)" -and [int]$Matches[1] -ge 10) {
                return $cand
            }
        }
    }
    return $null
}

function Find-HarnessBin {
    param([string[]]$Names, [string[]]$ExtraDirs)
    foreach ($d in $ExtraDirs) {
        if (-not $d) { continue }
        foreach ($n in $Names) {
            $p = Join-Path $d $n
            if (Test-Path $p) { return $p }
        }
    }
    foreach ($n in $Names) {
        $c = Get-Command $n -ErrorAction SilentlyContinue
        if ($c -and $c.Source) { return $c.Source }
    }
    return $null
}

function Download-File {
    param([string]$Url, [string]$OutFile)
    if (Test-Path $OutFile) {
        Write-Host "  [ok] $(Split-Path -Leaf $OutFile)" -ForegroundColor DarkGray
        return
    }
    Write-Host "  [descargando] $(Split-Path -Leaf $OutFile)..." -ForegroundColor Green
    & curl.exe -fL --retry 3 -C - -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) { throw "Falló la descarga ($LASTEXITCODE): $Url" }
}

$clientsBin = "$InstallDir\clients\bin"
New-Item -ItemType Directory -Force -Path $InstallDir, $clientsBin, "$InstallDir\clients\omp", "$InstallDir\clients\pi" | Out-Null

# Check/install Python 3.10+
$pyExe = Find-Python310
if (-not $pyExe) {
    Write-Host "[1/6] Python 3.10+ no encontrado. Instalando Python 3.12 vía winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        & winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) {
            throw "winget falló al instalar Python 3.12 (código $LASTEXITCODE). Instálalo manualmente desde https://www.python.org/downloads/windows/"
        }
        $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
        $pyExe = Find-Python310
        if (-not $pyExe) { $pyExe = "py" }
    } else {
        throw "Instala Python 3.12 desde https://www.python.org/downloads/windows/ (marca 'Add Python to PATH') y vuelve a ejecutar."
    }
}

# Helper to install/configure OpenCode 2, OMP, and Pi harnesses for :18940/v1 (safe with -HarnessesOnly)
function Install-ApexHarnesses {
    param([string]$PyCmd)
    Write-Host "`n[Harnesses] Verificando y configurando OpenCode 2, OMP y Pi para http://127.0.0.1:18940/v1..." -ForegroundColor Yellow
    $winArch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }

    $ocBin = Find-HarnessBin @("opencode2.exe", "opencode.exe", "opencode.cmd") @($clientsBin, "$env:USERPROFILE\.opencode\bin", "$env:USERPROFILE\.local\bin")
    if (-not $ocBin) {
        Write-Host "  -> Descargando OpenCode 2 CLI..." -ForegroundColor Cyan
        $ocScript = @'
import io, json, os, shutil, sys, tarfile, urllib.request
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass
arch, dest = sys.argv[1], sys.argv[2]
pkg = f'@opencode/cli-windows-{arch}'.replace('/', '%2f')
with urllib.request.urlopen(f'https://registry.npmjs.org/{pkg}/latest', timeout=20) as r:
    tgz_url = json.load(r)['dist']['tarball']
with urllib.request.urlopen(tgz_url, timeout=90) as r:
    raw = r.read()
out_exe = os.path.join(dest, 'opencode.exe')
with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:
    member = next(m for m in tf.getmembers() if m.name.endswith('/bin/opencode.exe'))
    src = tf.extractfile(member)
    with open(out_exe, 'wb') as f:
        shutil.copyfileobj(src, f)
shutil.copyfile(out_exe, os.path.join(dest, 'opencode2.exe'))
print(out_exe)
'@
        $tmpOc = Join-Path $env:TEMP ("install_opencode_apex_" + $PID + ".py")
        $ocScript | Set-Content -Path $tmpOc -Encoding UTF8
        try {
            if ($PyCmd -eq "py") { & py -3 $tmpOc $winArch $clientsBin } else { & $PyCmd $tmpOc $winArch $clientsBin }
            if ($LASTEXITCODE -ne 0) { Write-Warning "  Aviso: descarga de OpenCode 2 retornó código $LASTEXITCODE." }
        } catch {
            Write-Warning "  No se pudo descargar OpenCode 2 (sin conexión o proxy): $_"
        } finally {
            Remove-Item $tmpOc -Force -ErrorAction SilentlyContinue
        }
    } else {
        Write-Host "  [ok] OpenCode 2: $ocBin" -ForegroundColor Green
    }

    $ompBin = Find-HarnessBin @("omp.exe", "omp.cmd") @($clientsBin, "$env:LOCALAPPDATA\omp", "$env:USERPROFILE\.omp\bin", "$env:USERPROFILE\.local\bin")
    if (-not $ompBin) {
        Write-Host "  -> Descargando Oh My Pi (OMP)..." -ForegroundColor Cyan
        try {
            $env:PI_INSTALL_DIR = $clientsBin
            $ompInstaller = Invoke-RestMethod -Uri "https://omp.sh/install.ps1" -TimeoutSec 25
            & ([scriptblock]::Create($ompInstaller)) -Binary
        } catch {
            Write-Warning "  Aviso al instalar OMP desde omp.sh: $_"
        }
    } else {
        Write-Host "  [ok] OMP: $ompBin" -ForegroundColor Green
    }

    # Add $clientsBin to User PATH
    try {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        if (-not $userPath) { $userPath = "" }
        if ($userPath.Split(";") -notcontains $clientsBin) {
            $newPath = if ($userPath) { "$clientsBin;$userPath" } else { $clientsBin }
            [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        }
    } catch {}

    # Configure OpenCode (~/.config/opencode/opencode.json), OMP (clients/omp/models.yml), and Pi (clients/pi/models.json)
    # Pass paths via environment variables (never interpolate $InstallDir into single-quoted Python strings!)
    $env:APEX_INSTALL_DIR = $InstallDir
    $cfgPy = @'
import json, os, pathlib

install_dir = pathlib.Path(os.environ["APEX_INSTALL_DIR"])
app_dir = install_dir / "app"
venv_py = install_dir / "venv" / "Scripts" / "python.exe"
base_url = "http://127.0.0.1:18940/v1"

# 1. OpenCode 2 (~/.config/opencode/opencode.json)
oc_cfg = pathlib.Path.home() / ".config" / "opencode" / "opencode.json"
oc_cfg.parent.mkdir(parents=True, exist_ok=True)
try:
    oc_data = json.loads(oc_cfg.read_text(encoding="utf-8")) if oc_cfg.is_file() else {"$schema": "https://opencode.ai/config.json"}
except Exception:
    oc_data = {"$schema": "https://opencode.ai/config.json"}
prov = oc_data.setdefault("providers", {}).setdefault("apex", {})
prov["name"] = "ApexSwarm (Local)"
prov["package"] = "@opencode/ai/providers/openai-compatible"
prov.setdefault("settings", {}).update({"baseURL": base_url, "apiKey": "local", "timeout": False, "headerTimeout": 3600000, "chunkTimeout": 3600000})
mods = prov.setdefault("models", {})
for mid, out_lim in (("apex-swarm-auto", 16384), ("apex-swarm-max", 32768), ("apex-swarm-fast", 8192)):
    mods.setdefault(mid, {}).update({
        "name": mid, "modelID": mid,
        "capabilities": {"tools": True, "input": ["text", "image"], "output": ["text"]},
        "limit": {"context": 65536, "output": out_lim},
        "compatibility": {"reasoningField": "reasoning_content"},
    })
oc_data["model"] = "apex/apex-swarm-auto"
oc_data.setdefault("agents", {}).setdefault("title", {})["model"] = "apex/apex-swarm-fast"
oc_data.setdefault("share", "disabled")
oc_data.setdefault("mcp", {})["apexswarm"] = {
    "type": "local",
    "command": [str(venv_py) if venv_py.is_file() else "python", "-m", "inkling_lab.mcp_server"],
    "environment": {"PYTHONPATH": str(app_dir), "APEX_PROXY_URL": "http://127.0.0.1:18940"},
    "enabled": True,
}
oc_cfg.write_text(json.dumps(oc_data, indent=2, ensure_ascii=False), encoding="utf-8")

# 2. OMP (clients/omp/models.yml)
omp_yml = install_dir / "clients" / "omp" / "models.yml"
omp_yml.parent.mkdir(parents=True, exist_ok=True)
omp_obj = {
    "providers": {
        "apex": {
            "baseUrl": base_url,
            "api": "openai-completions",
            "apiKey": "local",
            "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": True, "maxTokensField": "max_tokens"},
            "models": [
                {"id": mid, "name": mid, "contextWindow": 65536, "maxTokens": out_lim, "input": ["text", "image"], "reasoning": mid != "apex-swarm-fast", "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
                for mid, out_lim in (("apex-swarm-fast", 8192), ("apex-swarm-max", 32768), ("apex-swarm-auto", 16384))
            ],
        }
    }
}
omp_yml.write_text(json.dumps(omp_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# 3. Pi (clients/pi/models.json)
pi_json = install_dir / "clients" / "pi" / "models.json"
pi_json.parent.mkdir(parents=True, exist_ok=True)
pi_obj = {
    "providers": {
        "apex": {
            "baseUrl": base_url,
            "api": "openai-completions",
            "apiKey": "local",
            "compat": {
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": True,
                "maxTokensField": "max_tokens",
                "requiresReasoningContentOnAssistantMessages": True,
            },
            "models": [
                {"id": mid, "name": mid, "contextWindow": 65536, "maxTokens": out_lim, "input": ["text", "image"], "reasoning": True}
                for mid, out_lim in (("apex-swarm-auto", 16384), ("apex-swarm-max", 32768), ("apex-swarm-fast", 8192))
            ],
        }
    }
}
pi_json.write_text(json.dumps(pi_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
'@
    $tmpCfg = Join-Path $env:TEMP ("precfg_harnesses_apex_" + $PID + ".py")
    $cfgPy | Set-Content -Path $tmpCfg -Encoding UTF8
    try {
        if ($PyCmd -eq "py") { & py -3 $tmpCfg } else { & $PyCmd $tmpCfg }
        if ($LASTEXITCODE -ne 0) { Write-Warning "  Aviso: preconfiguración de harnesses retornó código $LASTEXITCODE." }
    } finally {
        Remove-Item $tmpCfg -Force -ErrorAction SilentlyContinue
    }
}

if ($HarnessesOnly) {
    Install-ApexHarnesses -PyCmd $pyExe
    Write-Host "`n[ok] Harnesses OpenCode 2 / OMP / Pi verificados para ApexSwarm (:18940/v1)." -ForegroundColor Green
    exit 0
}

# 1. Detect GPU / VRAM / CUDA driver
$gpuName = "GPU / CPU genérica"
$computeCap = 0.0
$vramMiB = 0
$driverVer = 0.0
$gpuCount = 0
$gpuVendor = "amd_or_cpu"

try {
    $nv = & nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $nv) {
        $rows = @($nv -split "`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        if ($rows.Count -gt 0) {
            $gpuCount = $rows.Count
            $p = $rows[0] -split ","
            $gpuName = $p[0].Trim()
            $computeCap = [double]($p[1].Trim())
            $vramMiB = [int][double]($p[2].Trim())
            $driverMajor = ($p[3].Trim() -split "\.")[0]
            $driverVer = [double]$driverMajor
            $gpuVendor = "nvidia"
        }
    }
} catch {}

if ($gpuVendor -ne "nvidia") {
    Write-Warning "No se detectó nvidia-smi. Se configurará llama.cpp Vulkan/CPU automáticamente."
}

$useCuda13 = ($gpuVendor -eq "nvidia" -and $computeCap -ge 12.0 -and $driverVer -ge 580)
$vramGB = [math]::Round($vramMiB / 1024.0, 1)
$detectedEngine = if ($gpuVendor -eq "nvidia") { if ($WithClover) { "hybrid" } else { "strata" } } else { "llamacpp" }

Write-Host "  GPU detectada: $gpuName (x$gpuCount · ${vramGB} GB VRAM · vendor=$gpuVendor)" -ForegroundColor Green
Write-Host "  Motor elegido: $detectedEngine" -ForegroundColor Green
Write-Host "  Destino:       $InstallDir" -ForegroundColor Gray

# 2. Create directory layout & copy COMPLETE ApexSwarm Layer 3 runtime
Write-Host "`n[2/6] Copiando runtime completo ApexSwarm (inkling_lab/*, scripts/*, assets/*, windows/*)..." -ForegroundColor Yellow
$dirs = @(
    $InstallDir,
    "$InstallDir\app\inkling_lab",
    "$InstallDir\app\scripts",
    "$InstallDir\app\assets",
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

# Copy ALL inkling_lab/*.py + web_ui.html (prevents ImportError: jev_router / routing / swarm_board / etc.)
$inklingSrcDir = "$BundleRoot\inkling_lab"
if (-not (Test-Path "$inklingSrcDir\apex_server.py")) {
    throw "No se encontró inkling_lab\apex_server.py en $BundleRoot"
}
Get-ChildItem -Path $inklingSrcDir -Filter "*.py" -File | ForEach-Object {
    Copy-Item $_.FullName "$InstallDir\app\inkling_lab\$($_.Name)" -Force
}
if (Test-Path "$inklingSrcDir\web_ui.html") {
    Copy-Item "$inklingSrcDir\web_ui.html" "$InstallDir\app\inkling_lab\web_ui.html" -Force
}
if (-not (Test-Path "$InstallDir\app\inkling_lab\__init__.py")) {
    "" | Set-Content "$InstallDir\app\inkling_lab\__init__.py" -Encoding UTF8
}

# Copy ALL scripts/*.py (apex_swarm, apex_patch_swarm, apex_longctx_swarm, apex_component_swarm, apex_v4_arena, mflux_server, etc.)
if (Test-Path "$BundleRoot\scripts") {
    Get-ChildItem -Path "$BundleRoot\scripts" -Filter "*.py" -File | ForEach-Object {
        Copy-Item $_.FullName "$InstallDir\app\scripts\$($_.Name)" -Force
    }
}

# Copy assets/photon_jev and assets/webgl when present
foreach ($assetSub in @("photon_jev", "webgl")) {
    $srcAsset = Join-Path "$BundleRoot\assets" $assetSub
    if (Test-Path $srcAsset) {
        $dstAsset = Join-Path "$InstallDir\app\assets" $assetSub
        New-Item -ItemType Directory -Force -Path $dstAsset | Out-Null
        Copy-Item "$srcAsset\*" $dstAsset -Recurse -Force
        Write-Host "  [ok] assets/$assetSub copiado" -ForegroundColor DarkGray
    }
}

# Copy Windows scripts, launchers, icon, and native ApexSwarm Control.exe
Copy-Item "$PSScriptRoot\*" "$InstallDir\app\windows\" -Recurse -Force
if (Test-Path "$PSScriptRoot\ApexSwarm Control.exe") {
    Copy-Item "$PSScriptRoot\ApexSwarm Control.exe" "$InstallDir\ApexSwarm Control.exe" -Force
} elseif (Test-Path "$BundleRoot\windows\ApexSwarm Control.exe") {
    Copy-Item "$BundleRoot\windows\ApexSwarm Control.exe" "$InstallDir\ApexSwarm Control.exe" -Force
}

# Persist detected engine & hardware profile to %LOCALAPPDATA%\ApexSwarm\config.json
$cfgPath = "$InstallDir\config.json"
$cfgData = @{
    engine = $detectedEngine
    gpu_vendor = $gpuVendor
    gpu_name = $gpuName
    vram_gb = $vramGB
    eco_mode = ($vramGB -gt 0 -and $vramGB -lt 14) -or ($gpuVendor -ne "nvidia")
    auto_visual_qa = $true
    deep_lanes = $(if ($gpuVendor -eq "nvidia" -and $vramGB -ge 14) { 12 } else { 4 })
    tool_lanes = $(if ($gpuVendor -eq "nvidia" -and $vramGB -ge 14) { 6 } else { 4 })
}
if (Test-Path $cfgPath) {
    try {
        $existing = Get-Content $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($existing.engine -and $existing.engine -ne "auto") {
            # Keep user override unless it's strata on a non-NVIDIA machine
            if (-not ($existing.engine -eq "strata" -and $gpuVendor -ne "nvidia")) {
                $cfgData.engine = $existing.engine
            }
        }
        if ($null -ne $existing.eco_mode) { $cfgData.eco_mode = [bool]$existing.eco_mode }
        if ($null -ne $existing.auto_visual_qa) { $cfgData.auto_visual_qa = [bool]$existing.auto_visual_qa }
        if ($existing.deep_lanes) { $cfgData.deep_lanes = [int]$existing.deep_lanes }
        if ($existing.tool_lanes) { $cfgData.tool_lanes = [int]$existing.tool_lanes }
    } catch {}
}
$cfgData | ConvertTo-Json -Depth 4 | Set-Content -Path $cfgPath -Encoding UTF8
Write-Host "  [ok] Configuración guardada en $cfgPath (engine=$($cfgData.engine))" -ForegroundColor Green

# 3. Create isolated Python venv & install dependencies (checking $LASTEXITCODE!)
Write-Host "`n[3/6] Preparando entorno virtual Python..." -ForegroundColor Yellow
$venvPy = "$InstallDir\venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if ($pyExe -eq "py") { & py -3 -m venv "$InstallDir\venv" } else { & $pyExe -m venv "$InstallDir\venv" }
    if ($LASTEXITCODE -ne 0) { throw "No se pudo crear el entorno virtual Python (código $LASTEXITCODE)." }
}
& $venvPy -m pip install --upgrade --quiet pip
if ($LASTEXITCODE -ne 0) { Write-Warning "pip upgrade devolvió código $LASTEXITCODE (continuando con pip actual)." }

& $venvPy -m pip install --quiet fastapi uvicorn aiohttp jinja2 markupsafe regex pyyaml tqdm pillow pypdf psutil truststore
if ($LASTEXITCODE -ne 0) { throw "Falló la instalación de dependencias base Python (código $LASTEXITCODE)." }

# Optional packages (PHOTON-JEV + MCP + Playwright) - non-fatal if offline
Write-Host "  Instalando paquetes opcionales (safetensors, tokenizers, mcp, playwright)..." -ForegroundColor DarkGray
& $venvPy -m pip install --quiet safetensors tokenizers mcp
if ($LASTEXITCODE -ne 0) { Write-Warning "  Paquetes opcionales safetensors/tokenizers/mcp no instalados (modo offline o sin wheels)." }
& $venvPy -m pip install --quiet playwright
if ($LASTEXITCODE -eq 0) {
    & $venvPy -m playwright install chromium 2>$null
    if ($LASTEXITCODE -ne 0) { Write-Warning "  Chromium de Playwright omitido (la auditoría visual integrada del navegador seguirá activa)." }
} else {
    Write-Warning "  Playwright opcional no instalado (continuando sin bloqueo)."
}

# 4. Download prebuilt Windows GPU engines (Strata-Inkling 0.1.71 on NVIDIA, llama.cpp b12816 on AMD/Intel/CPU or Clover)
Write-Host "`n[4/6] Descargando motor GPU precompilado..." -ForegroundColor Yellow
if ($gpuVendor -eq "nvidia") {
    $strataFlavor = if ($useCuda13) { "cuda-cuda13" } else { "cuda-cuda12" }
    $strataTgz = "$InstallDir\engines\strata-inkling-0.1.71-windows-x86_64-$strataFlavor.tar.gz"
    $controlZip = "$InstallDir\engines\strata-control-0.1.70-windows-x86_64.zip"

    Download-File "https://github.com/Niko1221/Strata/releases/download/v0.2.23/strata-inkling-0.1.71-windows-x86_64-$strataFlavor.tar.gz" $strataTgz
    Download-File "https://github.com/Niko1221/Strata/releases/download/v0.2.23/strata-control-0.1.70-windows-x86_64.zip" $controlZip

    & tar.exe -xzf $strataTgz -C "$InstallDir\engines\strata-inkling"
    if ($LASTEXITCODE -ne 0) { throw "tar.exe falló extrayendo $strataTgz (código $LASTEXITCODE)." }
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

# 5. Download Inkling-2-Mini weights adapted to GPU vendor & VRAM
if (-not $SkipModelDownload) {
    $strataPackBase = "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/5623ceb47d7a01db827460ce1c23e7818a75661b"
    if ($gpuVendor -eq "nvidia" -and $vramGB -ge 22) {
        $ggufName = "Inkling-2-Mini-SQv2-20.strata"
        $ggufUrl = "$strataPackBase/$ggufName"
        $mmprojName = "Inkling-2-Mini-Vision-v2.strata"
        $mmprojUrl = "$strataPackBase/$mmprojName"
        $vramTier = ">=22 GB NVIDIA (Strata SQv2-20 lossless · 19.37 GB)"
    } elseif ($gpuVendor -eq "nvidia" -and $vramGB -ge 12) {
        $ggufName = "Inkling-2-Mini-SQ-10.strata"
        $ggufUrl = "$strataPackBase/$ggufName"
        $mmprojName = "Inkling-2-Mini-Vision-v2.strata"
        $mmprojUrl = "$strataPackBase/$mmprojName"
        $vramTier = "12-21 GB NVIDIA (Strata SQ-10 nativo · 10.47 GB)"
    } else {
        $ggufName = "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        $ggufUrl = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/$ggufName"
        $mmprojName = "mmproj-Inkling-2-Mini-BF16.gguf"
        $mmprojUrl = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/$mmprojName"
        $vramTier = "Vulkan / Eco <12 GB (GGUF GSQ-RCO Q2_K_XL · 9.79 GB)"
    }
    $installedGgufPath = "$InstallDir\models\inkling-2-mini\$ggufName"
    Write-Host "`n[5/6] Descargando Inkling-2-Mini adaptado: $vramTier..." -ForegroundColor Yellow
    Download-File $ggufUrl $installedGgufPath
    if ($gpuVendor -eq "nvidia") {
        Download-File "https://huggingface.co/strata-engine/Inkling-2-Mini-DFlash2/resolve/04ecd36faef74e696f0a7b6b3c119264442a6234/Inkling-2-Mini-DFlash2-mix.safetensors" "$InstallDir\models\inkling-2-mini\dflash2.safetensors"
    }
    Download-File $mmprojUrl "$InstallDir\models\inkling-2-mini\$mmprojName"

    $hfTokDir = "$InstallDir\models\inkling-hf-tok"
    New-Item -ItemType Directory -Force -Path $hfTokDir | Out-Null
    foreach ($tf in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "generation_config.json", "chat_template.jinja")) {
        try {
            Download-File "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/$tf" "$hfTokDir\$tf"
        } catch {
            if ($tf -eq "special_tokens_map.json") { "{}" | Set-Content "$hfTokDir\$tf" -Encoding UTF8 }
        }
    }
    $strataBin = Get-ChildItem -Path "$InstallDir\engines\strata-inkling" -Filter "strata-inkling.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($strataBin) {
        & $strataBin.FullName --export-tokenizer $installedGgufPath "$InstallDir\models\inkling-tok-pack" 2>$null
        if ($LASTEXITCODE -ne 0) { Write-Warning "  --export-tokenizer devolvió $LASTEXITCODE (se usará respaldo HF)." }
    }
    if (-not (Test-Path "$InstallDir\models\inkling-tok-pack\vocab.json")) {
        foreach ($tf in @("tokenizer.json", "chat_template.jinja")) {
            if (Test-Path "$hfTokDir\$tf") {
                Copy-Item "$hfTokDir\$tf" "$InstallDir\models\inkling-tok-pack\$tf" -Force
            }
        }
    }

    if ($WithClover) {
        Write-Host "`n[5b/6] Descargando Clover (Qwen3.6-35B-A3B MXFP4_MOE) para modo Híbrido..." -ForegroundColor Yellow
        Download-File "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-MXFP4_MOE.gguf" "$InstallDir\models\clover-35b\Qwen3.6-35B-A3B-MXFP4_MOE.gguf"
        if ($WithDFlash2) {
            Download-File "https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/resolve/main/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf" "$InstallDir\models\clover-35b\Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf"
        }
    }
}

# Pre-configure Harnesses (OpenCode 2, OMP, Pi) cleanly
Install-ApexHarnesses -PyCmd $venvPy

# 6. Create Desktop & Start Menu shortcuts pointing to native ApexSwarm Control.exe (with .bat fallback)
Write-Host "`n[6/6] Creando accesos directos en Escritorio y Menú Inicio..." -ForegroundColor Yellow
$icoPath = "$InstallDir\app\windows\ApexSwarmControl.ico"
$launcherTarget = if (Test-Path "$InstallDir\ApexSwarm Control.exe") {
    "$InstallDir\ApexSwarm Control.exe"
} elseif (Test-Path "$InstallDir\app\windows\ApexSwarm Control.exe") {
    "$InstallDir\app\windows\ApexSwarm Control.exe"
} else {
    "$InstallDir\app\windows\Abrir-ApexSwarm.bat"
}

$desktop = [Environment]::GetFolderPath("Desktop")
$startMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) "ApexSwarm Control"
New-Item -ItemType Directory -Force -Path $startMenuDir | Out-Null

$wsh = New-Object -ComObject WScript.Shell
foreach ($lnkPath in @(
    (Join-Path $desktop "ApexSwarm Control.lnk"),
    (Join-Path $startMenuDir "ApexSwarm Control.lnk")
)) {
    $lnk = $wsh.CreateShortcut($lnkPath)
    $lnk.TargetPath = $launcherTarget
    $lnk.WorkingDirectory = $InstallDir
    if (Test-Path $icoPath) { $lnk.IconLocation = "$icoPath,0" }
    $lnk.Description = "ApexSwarm Control v0.6.0 - Enjambre IA Local"
    $lnk.Save()
}

foreach ($entry in @(
    @{ Name = "OpenCode 2 (ApexSwarm).lnk"; Target = "$InstallDir\app\windows\Abrir-OpenCode-ApexSwarm.bat"; Desc = "OpenCode 2 conectado a ApexSwarm :18940" },
    @{ Name = "Oh My Pi - OMP (ApexSwarm).lnk"; Target = "$InstallDir\app\windows\Abrir-OMP-ApexSwarm.bat"; Desc = "Oh My Pi (OMP) conectado a ApexSwarm :18940" },
    @{ Name = "Pi Coding Agent (ApexSwarm).lnk"; Target = "$InstallDir\app\windows\Abrir-Pi-ApexSwarm.bat"; Desc = "Pi conectado a ApexSwarm :18940" },
    @{ Name = "Detener ApexSwarm.lnk"; Target = "$InstallDir\app\windows\Detener-ApexSwarm.bat"; Desc = "Detener motores y proxy de ApexSwarm" }
)) {
    if (Test-Path $entry.Target) {
        $sc = $wsh.CreateShortcut((Join-Path $startMenuDir $entry.Name))
        $sc.TargetPath = $entry.Target
        $sc.WorkingDirectory = "$InstallDir\app\windows"
        if (Test-Path $icoPath) { $sc.IconLocation = "$icoPath,0" }
        $sc.Description = $entry.Desc
        $sc.Save()
    }
}

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  ¡Instalación completada (v0.6.0 · engine=$($cfgData.engine))!" -ForegroundColor Green
Write-Host "  Abre 'ApexSwarm Control' desde tu Escritorio o Menú Inicio." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green

if ($LaunchAfterInstall) {
    if (Test-Path "$InstallDir\ApexSwarm Control.exe") {
        Start-Process -FilePath "$InstallDir\ApexSwarm Control.exe" -WorkingDirectory $InstallDir
    } else {
        & "$InstallDir\app\windows\start_apexswarm_windows.ps1" -InstallDir $InstallDir -OpenUI
    }
}
