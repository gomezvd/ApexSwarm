param(
    [string]$InstallDir = "$env:LOCALAPPDATA\ApexSwarm"
)

$pidDir = "$InstallDir\pids"
if (Test-Path $pidDir) {
    Get-ChildItem -Path $pidDir -Filter "*.pid" | ForEach-Object {
        $procId = (Get-Content $_.FullName -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($procId -match "^\d+$") {
            Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue
        }
        Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
    }
}
Get-Process -Name "strata-inkling", "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "[stack] ApexSwarm detenido." -ForegroundColor Yellow
