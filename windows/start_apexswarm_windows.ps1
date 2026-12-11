<#
.SYNOPSIS
    Starts the full ApexSwarm Control v0.6.0 stack on Windows (auto-detecting Strata-Inkling / llama.cpp Vulkan/CUDA / Hybrid),
    launches the unified OpenAI Proxy + 5-tab Web Control UI on :18940, and optionally opens a dedicated Edge/Chrome
    --app window with -WaitForUI clean shutdown on window close.
#>

param(
    [string]$InstallDir = "$env:LOCALAPPDATA\ApexSwarm",
    [ValidateSet("auto", "strata", "qwen4", "qwen4_xswap", "llamacpp", "clover", "hybrid", "splash", "tensorfold")]
    [string]$Engine = "auto",
    [int]$ProxyPort = 18940,
    [int]$BackendPort = 18888,
    [int]$CloverPort = 18938,
    [int]$Qwen4Port = 18970,
    [int]$MaxContext = 0,
    [int]$Parallel = 0,
    [string]$LoraPath = "",
    [switch]$EcoMode,
    [switch]$OpenUI,
    [switch]$WaitForUI
)

$ErrorActionPreference = "Stop"
$venvPy = "$InstallDir\venv\Scripts\python.exe"
$appDir = "$InstallDir\app"
$logDir = "$InstallDir\logs"
$pidDir = "$InstallDir\pids"
$cfgFile = "$InstallDir\config.json"
New-Item -ItemType Directory -Force -Path $logDir, $pidDir | Out-Null

if (-not (Test-Path $venvPy)) {
    throw "No se encontró el entorno Python en $venvPy. Ejecuta Instalar-ApexSwarm.bat o ApexSwarm-Windows-Setup-0.6.0.exe primero."
}

$env:PYTHONPATH = "$appDir;$appDir\scripts"
$env:PYTHONUTF8 = "1"

function Wait-HttpJson {
    param([string]$Url, [int]$TimeoutSec = 90, [System.Diagnostics.Process]$Process = $null)
    for ($i = 0; $i -lt $TimeoutSec; $i++) {
        if ($Process -and $Process.HasExited) { return $false }
        try {
            $r = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) { return $true }
        } catch {}
        Start-Sleep -Seconds 1
    }
    return $false
}

# Read persisted config.json when present
$savedCfg = $null
if (Test-Path $cfgFile) {
    try { $savedCfg = Get-Content $cfgFile -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $savedCfg = $null }
}

# Detect NVIDIA GPU, VRAM & System RAM
$hasNvidia = $false
$vramGB = 0.0
$ramGB = 0.0
try {
    $nvMem = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $nvMem) {
        $firstMiB = ($nvMem -split "`n" | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
        if ($firstMiB) {
            $hasNvidia = $true
            $vramGB = [math]::Round(([double]$firstMiB) / 1024.0, 1)
        }
    }
} catch {}
try {
    $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction Stop
    if ($cs -and $cs.TotalPhysicalMemory) {
        $ramGB = [math]::Round(([double]$cs.TotalPhysicalMemory) / 1GB, 1)
    }
} catch {}

# Resolve Engine = "auto" from config.json + installed runtime binaries (never crashes on non-NVIDIA!)
$strataBin = Get-ChildItem -Path "$InstallDir\engines\strata-inkling" -Filter "strata-inkling.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
$q4Bin = Get-ChildItem -Path "$InstallDir\engines\strata-q4-lite" -Filter "strata-q4-lite.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
$serveDirObj = Get-ChildItem -Path "$InstallDir\engines\strata-control-0.1.78" -Filter "serve" -Directory -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $serveDirObj) {
    $serveDirObj = Get-ChildItem -Path "$InstallDir\engines\strata-control" -Filter "serve" -Directory -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
}
$controlDir = if ($serveDirObj -and $serveDirObj.Parent) { $serveDirObj.Parent.FullName } else { $null }
$llamaBin = Get-ChildItem -Path "$InstallDir\engines\llamacpp" -Filter "llama-server.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1

if ($Engine -eq "auto" -and $savedCfg -and $savedCfg.engine) {
    $Engine = [string]$savedCfg.engine
}
if ($Engine -in @("auto", "splash", "tensorfold")) {
    if ($Engine -in @("splash", "tensorfold")) {
        Write-Host "[stack] Nota: '$Engine' es exclusivo de Apple Silicon; resolviendo motor Windows instalado..." -ForegroundColor Yellow
    }
    if ($hasNvidia -and $strataBin -and $controlDir) {
        $Engine = "strata"
    } elseif ($llamaBin) {
        $Engine = "llamacpp"
    } elseif ($strataBin -and $controlDir) {
        $Engine = "strata"
    } else {
        throw "No hay ningún motor GPU instalado (ni Strata-Inkling ni llama.cpp) en $InstallDir\engines\. Ejecuta Instalar-ApexSwarm.bat."
    }
}
# Guard: if strata/hybrid requested on non-NVIDIA without strata binary, gracefully fall back to llamacpp
if (($Engine -eq "strata" -or $Engine -eq "hybrid") -and (-not $strataBin -or -not $controlDir)) {
    if ($llamaBin) {
        Write-Warning "[stack] Strata-Inkling no instalado; cambiando automáticamente a llama.cpp."
        $Engine = "llamacpp"
    } else {
        throw "Strata-Inkling no instalado en $InstallDir\engines\strata-inkling."
    }
}

# Apply saved EcoMode / Lanes defaults if not overridden by CLI
if (-not $EcoMode -and $savedCfg -and $savedCfg.eco_mode -eq $true) {
    $EcoMode = $true
}
if ($savedCfg -and $savedCfg.auto_visual_qa -eq $false) {
    $env:APEX_AUTO_VISUAL_QA = "0"
} else {
    $env:APEX_AUTO_VISUAL_QA = "1"
}

$kvOffload = "auto"
if ($vramGB -gt 0 -and $vramGB -lt 14) {
    if ($Parallel -le 0) { $Parallel = 2 }
    if ($MaxContext -le 0) { $MaxContext = 16384 }
    $EcoMode = $true
    $kvOffload = "on"
} elseif ($vramGB -gt 0 -and $vramGB -lt 22) {
    if ($vramGB -ge 15.5) {
        # Strata 0.1.71 disables DFlash 2 on 2..15 slots for <24 GiB GPUs, but enables it at 16 slots (+34-38% tok/s)
        if ($Parallel -le 0) { $Parallel = $(if ($Engine -in @("strata", "qwen4_xswap")) { 16 } else { 8 }) }
        if ($MaxContext -le 0) { $MaxContext = 49152 }
    } else {
        if ($Parallel -le 0) { $Parallel = 4 }
        if ($MaxContext -le 0) { $MaxContext = 32768 }
        $EcoMode = $true
    }
    $kvOffload = "auto"
} else {
    if ($Parallel -le 0) { $Parallel = $(if ($EcoMode) { 4 } else { 8 }) }
    if ($MaxContext -le 0) { $MaxContext = $(if ($EcoMode) { 32768 } else { 65536 }) }
}

$deepLanes = if ($savedCfg -and $savedCfg.deep_lanes) { [int]$savedCfg.deep_lanes } else { 12 }
$toolLanes = if ($savedCfg -and $savedCfg.tool_lanes) { [int]$savedCfg.tool_lanes } else { 6 }
if ($EcoMode -or ($vramGB -gt 0 -and $vramGB -lt 12) -or (-not $hasNvidia)) {
    $deepLanes = [math]::Min($deepLanes, 4)
    $toolLanes = [math]::Min($toolLanes, 4)
} elseif ($vramGB -gt 0 -and $vramGB -lt 22) {
    # 16 GB GPUs: run full 8-lane Stage A -> WaveBlackboard -> Stage B cascade cleanly without OOM
    $deepLanes = [math]::Min($deepLanes, 8)
    $toolLanes = [math]::Min($toolLanes, 6)
}
if ($deepLanes -ge 4 -and $deepLanes -lt 8) {
    if (-not $env:APEX_ECO48_CASCADE) { $env:APEX_ECO48_CASCADE = "1" }
    if (-not $env:APEX_AGGRESSIVE_CASCADE_EXIT) { $env:APEX_AGGRESSIVE_CASCADE_EXIT = "1" }
}

function Resolve-InklingGguf {
    param(
        [string]$Dir,
        [string]$TargetEngine = "strata"
    )
    if ($TargetEngine -eq "llamacpp") {
        # llama-server.exe CANNOT load .strata files - strictly prefer .gguf!
        $preferredGguf = @(
            "Inkling-2-Mini-UD-Q4_K_M.gguf",
            "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
        )
        if ($vramGB -eq 0 -or $vramGB -lt 12) {
            $preferredGguf = @("Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "Inkling-2-Mini-UD-Q4_K_M.gguf")
        }
        foreach ($fn in $preferredGguf) {
            $p = Join-Path $Dir $fn
            if (Test-Path $p) { return $p }
        }
        $anyGguf = Get-ChildItem -Path $Dir -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "mmproj*" } | Select-Object -First 1
        if ($anyGguf) { return $anyGguf.FullName }
        return (Join-Path $Dir "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")
    }

    # Strata engine: prefer .strata native packs when VRAM allows, fallback to GGUF
    $preferred = @(
        "Inkling-2-Mini-SQv2-20.strata",
        "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "Inkling-2-Mini-SQ-10.strata",
        "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
    )
    if ($vramGB -gt 0 -and $vramGB -lt 12) {
        $preferred = @("Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", "Inkling-2-Mini-SQ-10.strata", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "Inkling-2-Mini-SQv2-20.strata")
    } elseif ($vramGB -ge 15.5 -and $ramGB -ge 48) {
        # 16 GB VRAM + >=48 GB RAM: Strata adaptive hybrid VRAM+RAM runs lossless SQv2-20 (93.3% Hard-7, +31.8 pp over SQ-10)
        $preferred = @("Inkling-2-Mini-SQv2-20.strata", "Inkling-2-Mini-SQ-10.strata", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf")
    } elseif ($vramGB -gt 0 -and $vramGB -lt 22) {
        $preferred = @("Inkling-2-Mini-SQ-10.strata", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", "Inkling-2-Mini-SQv2-20.strata")
    }
    foreach ($fn in $preferred) {
        $p = Join-Path $Dir $fn
        if (Test-Path $p) { return $p }
    }
    $anyModel = Get-ChildItem -Path $Dir -Include "Inkling-2-Mini-*.strata","Inkling-2-Mini-*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($anyModel) { return $anyModel.FullName }
    return (Join-Path $Dir "Inkling-2-Mini-SQv2-20.strata")
}

function Resolve-InklingMmproj {
    param([string]$Dir, [string]$TargetEngine = "strata")
    $cands = if ($TargetEngine -eq "llamacpp") {
        @("mmproj-Inkling-2-Mini-BF16.gguf", "mmproj-F16.gguf")
    } else {
        @("Inkling-2-Mini-Vision-v2.strata", "mmproj-Inkling-2-Mini-BF16.gguf", "mmproj-F16.gguf")
    }
    foreach ($fn in $cands) {
        $p = Join-Path $Dir $fn
        if (Test-Path $p) { return $p }
    }
    return ""
}

if ([string]::IsNullOrWhiteSpace($LoraPath) -and -not [string]::IsNullOrWhiteSpace($env:APEX_LLAMA_LORA)) {
    $LoraPath = $env:APEX_LLAMA_LORA
}

$backendModel = "inkling-2-mini"
$proxyBackendEngine = $Engine
$proxyBackendPort = $BackendPort
$fastArgs = @()
$specialistArgs = @()

# 0. Start Qwen4-35B-A3B backend via Strata 0.2.29 (strata-q4-lite CUDA 13) for -Engine qwen4 / qwen4_xswap
if ($Engine -eq "qwen4" -or $Engine -eq "qwen4_xswap") {
    if (-not $q4Bin -or -not $controlDir) {
        throw "strata-q4-lite.exe o strata-control 0.1.78 no instalado en $InstallDir\engines\strata-q4-lite."
    }
    $q4Dir = "$InstallDir\models\qwen4-35b-a3b"
    $q4Model = @("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-Balanced.strata", "Qwen4-35B-A3B-Ultra.strata") | ForEach-Object { Join-Path $q4Dir $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $q4Model) { throw "No se encontró Qwen4-35B-A3B-*.strata en $q4Dir." }
    $q4Ple = @("Qwen4-35B-A3B-PLE-Q8_0.gguf", "Qwen4-35B-A3B-PLE-Q4.gguf") | ForEach-Object { Join-Path $q4Dir $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
    $q4Mtp = Join-Path $q4Dir "Qwen4-35B-A3B-MTP.strata"
    $q4Vis = Join-Path $q4Dir "Qwen4-35B-A3B-Vision.strata"
    $q4Tok = Join-Path $q4Dir "tokenizer"
    if (-not (Test-Path "$q4Tok\vocab.json")) {
        $q4TokHf = Join-Path $q4Dir "tokenizer-hf"
        if (-not (Test-Path "$q4TokHf\tokenizer.json") -and (Test-Path "$q4Tok\tokenizer.json")) {
            New-Item -ItemType Directory -Force -Path $q4TokHf | Out-Null
            Copy-Item "$q4Tok\*" "$q4TokHf\" -Force
        }
        if (Test-Path "$q4TokHf\tokenizer.json") {
            $env:APEX_Q4_TOOLS = "$controlDir\tools"
            $env:APEX_Q4_RAW = $q4TokHf
            $env:APEX_Q4_OUT_PARENT = $q4Dir
            & $venvPy -c "import os, pathlib, sys; sys.path.insert(0, os.environ['APEX_Q4_TOOLS']); import strata_tokenizer; strata_tokenizer.extract_hf(pathlib.Path(os.environ['APEX_Q4_RAW']), pathlib.Path(os.environ['APEX_Q4_OUT_PARENT']), pre='qwen35')"
        }
    }
    $q4BuildName = if ($q4Model -match "Balanced") { "qwen4-35b-a3b-balanced" } elseif ($q4Model -match "Ultra") { "qwen4-35b-a3b-ultra" } else { "qwen4-35b-a3b-compact" }

    if (-not (Wait-HttpJson "http://127.0.0.1:$Qwen4Port/v1/models" 2)) {
        $q4Ctx = if ($MaxContext -gt 0) { [math]::Max($MaxContext, 65536) } else { 65536 }
        $q4Par = if ($vramGB -ge 15.5) { 8 } else { 4 }
        $qArgs = @("--model", $q4Model, "--max-ctx", "$q4Ctx", "--parallel", "$q4Par")
        if ($q4Ple -and (Test-Path $q4Ple)) { $qArgs += @("--ple-gguf", $q4Ple) }
        if (Test-Path $q4Vis) { $qArgs += @("--vision", $q4Vis) }

        $qCfg = @{
            arch = "qwen4exp_q4_lite"
            exe = $q4Bin.FullName
            cwd = $q4Bin.DirectoryName
            args = $qArgs
            tokenizer = $q4Tok
            model_name = $q4BuildName
            log = "$logDir\strata-qwen4-engine.log"
            port = $Qwen4Port
            gpu = 0
            effort = "off"
            thinking = "off"
            ui_thinking_written = "off"
        }
        if (Test-Path $q4Mtp) {
            $qCfg.qwen4_mtp = $q4Mtp
            $qCfg.qwen4_mtp_mode = "on"
            $qCfg.drafting = "mtp"
        }
        $qCfgPath = "$InstallDir\strata-qwen4.json"
        $qCfg | ConvertTo-Json -Depth 5 | Set-Content -Path $qCfgPath -Encoding UTF8

        Write-Host "[stack] Iniciando Strata Qwen4-35B-A3B ($q4BuildName · CUDA · ${vramGB} GB VRAM · ${q4Par}L · ctx=$q4Ctx) en :$Qwen4Port..." -ForegroundColor Cyan
        $pQ4 = Start-Process -FilePath $venvPy -ArgumentList @("-m", "serve.server", "--engine", "strata", "--config", $qCfgPath, "--port", "$Qwen4Port") `
            -WorkingDirectory $controlDir -RedirectStandardOutput "$logDir\strata-qwen4-server.log" -RedirectStandardError "$logDir\strata-qwen4-server.err.log" `
            -WindowStyle Hidden -PassThru
        $pQ4.Id | Set-Content "$pidDir\strata-qwen4.pid"

        if (-not (Wait-HttpJson "http://127.0.0.1:$Qwen4Port/v1/models" 240 $pQ4)) {
            if ($pQ4.HasExited) { Get-Content "$logDir\strata-qwen4-server.err.log" -Tail 20 -ErrorAction SilentlyContinue | Write-Host -ForegroundColor Red }
            throw "Strata Qwen4-35B-A3B no respondió en :$Qwen4Port. Revisa $logDir\strata-qwen4-server.err.log"
        }
    } else {
        Write-Host "[stack] Strata Qwen4-35B-A3B ya activo en :$Qwen4Port" -ForegroundColor Green
    }

    $proxyBackendPort = $Qwen4Port
    $backendModel = $q4BuildName
    $proxyBackendEngine = "strata"
    if ($Engine -eq "qwen4_xswap") {
        $env:APEX_EXCLUSIVE_SWAP = "1"
        $env:APEX_ECO48_CASCADE = "1"
        $specialistArgs = @("--specialist-backend-url", "http://127.0.0.1:$BackendPort", "--specialist-backend-model", "inkling-2-mini")
    }
}

# 1. Start Inkling-2-Mini backend (Primary for strata/hybrid, or --lazy Specialist for qwen4_xswap)
if ($Engine -eq "strata" -or $Engine -eq "hybrid" -or $Engine -eq "qwen4_xswap") {
    $inklingLazy = ($Engine -eq "qwen4_xswap")
    if (-not [string]::IsNullOrWhiteSpace($LoraPath)) {
        Write-Host "[stack] WARNING: strata-inkling 0.1.71 no soporta --lora en runtime (ignorando '$LoraPath'). Usa -Engine llamacpp -LoraPath `"$LoraPath`"." -ForegroundColor Yellow
    }
    if (-not (Wait-HttpJson "http://127.0.0.1:$BackendPort/v1/models" 2)) {
        if (-not $strataBin -or -not $controlDir) {
            throw "Strata-Inkling no instalado correctamente en $InstallDir\engines\strata-inkling."
        }
        $inklingDir = "$InstallDir\models\inkling-2-mini"
        $modelPath = Resolve-InklingGguf -Dir $inklingDir -TargetEngine "strata"
        $dflash2Path = "$inklingDir\dflash2.safetensors"
        $mmprojPath = Resolve-InklingMmproj -Dir $inklingDir -TargetEngine "strata"
        $tokPack = "$InstallDir\models\inkling-tok-pack"
        if (-not (Test-Path "$tokPack\vocab.json")) {
            New-Item -ItemType Directory -Force -Path $tokPack | Out-Null
            foreach ($tf in @("tokenizer.json", "chat_template.jinja")) {
                $hfSrc = "$InstallDir\models\inkling-hf-tok\$tf"
                if ((Test-Path $hfSrc) -and -not (Test-Path "$tokPack\$tf")) {
                    Copy-Item $hfSrc "$tokPack\$tf" -Force
                }
            }
        }

        $sArgs = @("--native", $modelPath, "--max-context", "$MaxContext", "--parallel", "$Parallel", "--kv", "k8v4", "--kv-offload", $kvOffload)
        # Note: strata-inkling 0.1.71 auto-loads dflash2.safetensors beside the model when drafting="dflash2" (does not accept --dflash2).
        if ($mmprojPath -and (Test-Path $mmprojPath)) { $sArgs += @("--vision", $mmprojPath) }

        $cfgObj = @{
            arch = "inkling2_loop"
            exe = $strataBin.FullName
            cwd = $strataBin.DirectoryName
            args = $sArgs
            tokenizer = $tokPack
            model_name = "inkling-2-mini"
            log = "$logDir\strata-engine.log"
            port = $BackendPort
            gpu = 0
            drafting = $(if (Test-Path $dflash2Path) { "dflash2" } else { "off" })
        }
        if (Test-Path $dflash2Path) { $cfgObj.draft_model = $dflash2Path }

        $cfgPath = "$InstallDir\strata-inkling.json"
        $cfgObj | ConvertTo-Json -Depth 5 | Set-Content -Path $cfgPath -Encoding UTF8

        $inkServeArgs = @("-m", "serve.server", "--engine", "strata", "--config", $cfgPath, "--port", "$BackendPort")
        if ($inklingLazy) { $inkServeArgs += "--lazy" }
        $lazyLabel = if ($inklingLazy) { " [LAZY Specialist · 0 MiB VRAM idle]" } else { "" }
        Write-Host "[stack] Iniciando Strata-Inkling 0.1.71 + DFlash 2 (CUDA · ${vramGB} GB VRAM · ${Parallel}L · ctx=$MaxContext · kv-offload=$kvOffload)$lazyLabel en :$BackendPort..." -ForegroundColor Cyan
        $pStrata = Start-Process -FilePath $venvPy -ArgumentList $inkServeArgs `
            -WorkingDirectory $controlDir -RedirectStandardOutput "$logDir\strata-server.log" -RedirectStandardError "$logDir\strata-server.err.log" `
            -WindowStyle Hidden -PassThru
        $pStrata.Id | Set-Content "$pidDir\strata.pid"

        if (-not (Wait-HttpJson "http://127.0.0.1:$BackendPort/v1/models" 240 $pStrata)) {
            if ($pStrata.HasExited) { Get-Content "$logDir\strata-server.err.log" -Tail 15 -ErrorAction SilentlyContinue | Write-Host -ForegroundColor Red }
            throw "Strata-Inkling no respondió en :$BackendPort. Revisa $logDir\strata-server.err.log"
        }
    } else {
        Write-Host "[stack] Strata-Inkling ya activo en :$BackendPort" -ForegroundColor Green
    }
}

# 2. Start llama.cpp backend (standalone llamacpp, standalone clover, or hybrid fast Clover)
if ($Engine -eq "llamacpp" -or $Engine -eq "clover" -or $Engine -eq "hybrid") {
    if (-not $llamaBin) {
        throw "llama-server.exe no encontrado en $InstallDir\engines\llamacpp."
    }
    $targetPort = if ($Engine -eq "hybrid" -or $Engine -eq "clover") { $CloverPort } else { $BackendPort }
    $isCloverModel = ($Engine -eq "clover" -or $Engine -eq "hybrid")
    $ggufPath = if ($isCloverModel) {
        "$InstallDir\models\clover-35b\Qwen3.6-35B-A3B-MXFP4_MOE.gguf"
    } else {
        Resolve-InklingGguf -Dir "$InstallDir\models\inkling-2-mini" -TargetEngine "llamacpp"
    }
    if (-not (Test-Path $ggufPath)) { throw "Modelo GGUF no encontrado: $ggufPath" }

    if ($Engine -eq "hybrid") {
        $fastArgs = @("--fast-backend-url", "http://127.0.0.1:$CloverPort", "--fast-backend-model", "clover-35b-a3b")
    } elseif ($Engine -eq "clover") {
        $BackendPort = $CloverPort
        $proxyBackendPort = $CloverPort
        $backendModel = "clover-35b-a3b"
    }

    if (-not (Wait-HttpJson "http://127.0.0.1:$targetPort/v1/models" 2)) {
        $lArgs = @(
            "-m", $ggufPath,
            "-ngl", "99",
            "-c", "$MaxContext",
            "-np", "$Parallel",
            "--flash-attn", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--alias", $(if ($isCloverModel) { "clover-35b-a3b" } else { "inkling-2-mini" }),
            "--host", "127.0.0.1",
            "--port", "$targetPort"
        )
        if ($Engine -eq "llamacpp" -and -not [string]::IsNullOrWhiteSpace($LoraPath)) {
            if (Test-Path $LoraPath) {
                $lArgs += @("--lora", $LoraPath)
                Write-Host "[stack] LoRA adapter habilitado (--lora $LoraPath) - ideal para flujos pi / reasoning_effort=none (p. ej. harness-hub/Inkling-2-Mini-pi-adapted-preview-GGUF)." -ForegroundColor Cyan
            } else {
                Write-Host "[stack] WARNING: LoRA no encontrado en '$LoraPath'; continuando sin --lora." -ForegroundColor Yellow
            }
        }
        if ($Engine -eq "hybrid" -and $hasNvidia) {
            $gpuRows = @(& nvidia-smi --query-gpu=index --format=csv,noheader 2>$null | Where-Object { $_.Trim() })
            if ($gpuRows.Count -ge 2) { $lArgs += @("--main-gpu", "1", "--tensor-split", "0,1") }
        }
        Write-Host "[stack] Iniciando llama-server.exe ($Engine · ${Parallel}L) en :$targetPort..." -ForegroundColor Cyan
        $pLlama = Start-Process -FilePath $llamaBin.FullName -ArgumentList $lArgs `
            -WorkingDirectory $llamaBin.DirectoryName -RedirectStandardOutput "$logDir\llamacpp-$targetPort.log" -RedirectStandardError "$logDir\llamacpp-$targetPort.err.log" `
            -WindowStyle Hidden -PassThru
        $pLlama.Id | Set-Content "$pidDir\llamacpp-$targetPort.pid"

        if (-not (Wait-HttpJson "http://127.0.0.1:$targetPort/v1/models" 90 $pLlama)) {
            if ($pLlama.HasExited) { Get-Content "$logDir\llamacpp-$targetPort.err.log" -Tail 15 -ErrorAction SilentlyContinue | Write-Host -ForegroundColor Red }
            throw "llama-server.exe no respondió en :$targetPort. Revisa $logDir\llamacpp-$targetPort.err.log"
        }
    }
}

# 3. Enable PHOTON-JEV (<2ms System-1 router) automatically if model weights + Python runtime are available
$jevArgs = @()
$photonWeights = "$appDir\assets\photon_jev\model.safetensors"
if (Test-Path $photonWeights) {
    & $venvPy -c "import safetensors, tokenizers" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $jevArgs = @("--jev-mode", "photon", "--jev-policy", "balanced")
        Write-Host "[stack] PHOTON-JEV activado ($photonWeights)" -ForegroundColor Green
    } else {
        Write-Host "[stack] PHOTON-JEV pesos detectados pero falta safetensors/tokenizers; usando respaldo heurístico." -ForegroundColor Yellow
    }
}

# 4. Start ApexSwarm OpenAI Proxy + Unified Web Control UI on :18940
if (-not (Wait-HttpJson "http://127.0.0.1:$ProxyPort/health" 2)) {
    $proxyArgs = @(
        "-u", "-m", "inkling_lab.apex_server",
        "--host", "127.0.0.1",
        "--port", "$ProxyPort",
        "--backend-url", "http://127.0.0.1:$proxyBackendPort",
        "--backend-model", $backendModel,
        "--backend-engine", $proxyBackendEngine,
        "--deep-lanes", "$deepLanes",
        "--tool-lanes", "$toolLanes"
    ) + $fastArgs + $specialistArgs + $jevArgs
    if ($EcoMode) { $proxyArgs += "--eco-mode" }

    Write-Host "[stack] Iniciando ApexSwarm Proxy + Control UI (deep=$deepLanes tool=$toolLanes eco=$EcoMode) en http://127.0.0.1:$ProxyPort/..." -ForegroundColor Cyan
    $pProxy = Start-Process -FilePath $venvPy -ArgumentList $proxyArgs `
        -WorkingDirectory $appDir -RedirectStandardOutput "$logDir\apex-proxy.log" -RedirectStandardError "$logDir\apex-proxy.err.log" `
        -WindowStyle Hidden -PassThru
    $pProxy.Id | Set-Content "$pidDir\proxy.pid"

    if (-not (Wait-HttpJson "http://127.0.0.1:$ProxyPort/health" 30 $pProxy)) {
        if ($pProxy.HasExited) { Get-Content "$logDir\apex-proxy.err.log" -Tail 15 -ErrorAction SilentlyContinue | Write-Host -ForegroundColor Red }
        throw "ApexSwarm Proxy no arrancó. Revisa $logDir\apex-proxy.err.log"
    }
}

Write-Host "`nApexSwarm Stack READY -> http://127.0.0.1:$ProxyPort/ (API: /v1 | engine=$Engine | deep=$deepLanes | tool=$toolLanes)" -ForegroundColor Green

# 5. Open dedicated frameless Edge / Chrome App window (with optional -WaitForUI clean shutdown on close!)
if ($OpenUI) {
    $browserProfile = "$InstallDir\browser-profile"
    New-Item -ItemType Directory -Force -Path $browserProfile | Out-Null
    $browser = @(
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "${env:ProgramFiles}\Microsoft\Edge\Application\msedge.exe",
        "${env:ProgramFiles}\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

    if ($browser) {
        $bArgs = @(
            "--app=http://127.0.0.1:$ProxyPort/",
            "--user-data-dir=$browserProfile",
            "--window-size=1380,880",
            "--new-window",
            "--disable-background-mode",
            "--no-first-run",
            "--no-default-browser-check"
        )
        $swUi = [System.Diagnostics.Stopwatch]::StartNew()
        $uiProc = Start-Process -FilePath $browser -ArgumentList $bArgs -PassThru
        if ($WaitForUI -and $uiProc) {
            Write-Host "[stack] Esperando cierre de ventana ApexSwarm Control (PID $($uiProc.Id))..." -ForegroundColor DarkGray
            $shouldStop = $true
            try {
                $uiProc.WaitForExit()
                # Edge/Chrome on Windows often delegates to an existing process and exits the launcher stub PID in <5s.
                if ($swUi.Elapsed.TotalSeconds -lt 6) {
                    Start-Sleep -Milliseconds 600
                    $escapedProf = [regex]::Escape($browserProfile)
                    $alive = @(Get-CimInstance Win32_Process -Filter "Name='msedge.exe' OR Name='chrome.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -and ($_.CommandLine -match $escapedProf) })
                    if ($alive.Count -gt 0) {
                        Write-Host "[stack] Edge/Chrome delegó la ventana; rastreando $($alive.Count) proceso(s) del perfil..." -ForegroundColor DarkGray
                        while ($true) {
                            Start-Sleep -Seconds 2
                            $still = @(Get-CimInstance Win32_Process -Filter "Name='msedge.exe' OR Name='chrome.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -and ($_.CommandLine -match $escapedProf) })
                            if ($still.Count -eq 0) { break }
                        }
                    } else {
                        # Delegated to an untracked Edge process: keep the stack alive instead of shutting it down immediately!
                        Write-Host "[stack] Edge delegó la ventana a una instancia existente; manteniendo el stack activo en :$ProxyPort." -ForegroundColor Yellow
                        $shouldStop = $false
                    }
                }
            } finally {
                if ($shouldStop) {
                    Write-Host "[stack] Ventana cerrada; deteniendo stack limpiamente..." -ForegroundColor Yellow
                    & "$PSScriptRoot\stop_apexswarm_windows.ps1" -InstallDir $InstallDir
                }
            }
        }
    } else {
        Start-Process "http://127.0.0.1:$ProxyPort/"
    }
}
