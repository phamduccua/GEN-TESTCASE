# Run k=2/k=3 using saved generators; no chat2api/LLM required.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:USE_TORCH = "0"
$env:USE_TF = "0"
$Logs = Join-Path $Root "eval\logs"
New-Item -ItemType Directory -Force $Logs | Out-Null
$PidFile = Join-Path $Logs "k23.pid"

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

if (Test-Path $PidFile) {
    $old = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
        Say "run_k23 ĐANG chạy (pid $old). Log: eval\logs\k23.log"
        exit 0
    }
    Remove-Item $PidFile -Force
}

function DockerUp { docker info *> $null; return ($LASTEXITCODE -eq 0) }
if (-not (DockerUp)) {
    Say "Bật Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe" -WindowStyle Hidden
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (DockerUp)) {
        if ((Get-Date) -gt $deadline) { Say "Docker không lên sau 5 phút - dừng."; exit 1 }
        Start-Sleep -Seconds 5
    }
}
Say "Docker sẵn sàng."

docker start tcgen-judge *> $null
if ($LASTEXITCODE -ne 0) { Say "Không bật được tcgen-judge - chạy CHAY.bat một lần để tạo container."; exit 1 }
Say "tcgen-judge ready. Reusing saved generators; no LLM required."

$p = Start-Process python -ArgumentList "-u", "run_k23.py" -WorkingDirectory $Root `
     -RedirectStandardOutput (Join-Path $Logs "k23.log") `
     -RedirectStandardError (Join-Path $Logs "k23.err.log") -WindowStyle Hidden -PassThru
Set-Content -Path $PidFile -Value $p.Id
Say "Đã chạy run_k23 ở nền (pid $($p.Id))."
Say "Theo dõi : Get-Content eval\logs\k23.log -Wait   (chi tiết: eval\logs\k23_*.log)"
Say "Dừng     : taskkill /PID $($p.Id) /T /F"
