<#
.SYNOPSIS
    Safely stops ApexSwarm Windows stack processes by validating PID process names
    and clearing any orphaned listeners on ports 18940, 18888, 18938, and 18970.
#>

param(
    [string]$InstallDir = "$env:LOCALAPPDATA\ApexSwarm"
)

$allowedNames = @("python", "pythonw", "strata-inkling", "strata-q4-lite", "strata", "llama-server", "serve")

function Stop-SafeProcessId {
    param([int]$TargetPid)
    if ($TargetPid -le 0 -or $TargetPid -eq $PID) { return }
    try {
        $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
        if ($proc) {
            $pname = $proc.ProcessName.ToLowerInvariant()
            if ($allowedNames -contains $pname) {
                Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {}
}

$pidDir = "$InstallDir\pids"
if (Test-Path $pidDir) {
    Get-ChildItem -Path $pidDir -Filter "*.pid" -ErrorAction SilentlyContinue | ForEach-Object {
        $procId = (Get-Content $_.FullName -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($procId -match "^\d+$") {
            Stop-SafeProcessId -TargetPid ([int]$procId)
        }
        Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
    }
}

# Stop any orphaned ApexSwarm listeners on known stack ports
foreach ($port in @(18940, 18888, 18938, 18970)) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        foreach ($c in $conns) {
            if ($c.OwningProcess -gt 0) {
                Stop-SafeProcessId -TargetPid ([int]$c.OwningProcess)
            }
        }
    } catch {}
}

Get-Process -Name "strata-inkling", "strata-q4-lite", "strata", "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "[stack] ApexSwarm detenido limpiamente." -ForegroundColor Yellow
