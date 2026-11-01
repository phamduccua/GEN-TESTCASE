# CHẠY prune_suite.py ở nền (bộ test update ours_pruned): bật Docker Desktop -> tcgen-judge
# -> chạy đầy đủ các S− bị loại trên bộ ours, rồi lọc test. Chạy lại được: kết quả lưu đệm
# ở eval/runs/<ID>/ours_negfull.jsonl. Tham số đầu = số luồng (mặc định 3).
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:USE_TORCH = "0"
$env:USE_TF = "0"
$Out = Join-Path $Root "eval\logs"
New-Item -ItemType Directory -Force $Out | Out-Null
$PidFile = Join-Path $Out "prune.pid"

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

if (Test-Path $PidFile) {
    $old = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
        Say "prune_suite is already running (pid $old). Log: eval\logs\prune.log"
        exit 0
    }
    Remove-Item $PidFile -Force
}

function DockerUp { docker info *> $null; return ($LASTEXITCODE -eq 0) }
if (-not (DockerUp)) {
    Say "Starting Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (DockerUp)) {
        if ((Get-Date) -gt $deadline) { Say "Docker did not come up in 5 minutes - abort."; exit 1 }
        Start-Sleep -Seconds 5
    }
}
docker start tcgen-judge *> $null
if ($LASTEXITCODE -ne 0) { Say "Cannot start tcgen-judge - run CHAY.bat once to create the container."; exit 1 }
Say "tcgen-judge is up."

$workers = if ($args.Count -ge 1) { $args[0] } else { "3" }
$p = Start-Process python -ArgumentList "-u", "prune_suite.py", "--workers", $workers -WorkingDirectory $Root `
     -RedirectStandardOutput (Join-Path $Out "prune.log") `
     -RedirectStandardError (Join-Path $Out "prune.err.log") -WindowStyle Hidden -PassThru
Set-Content -Path $PidFile -Value $p.Id
Say "prune_suite started in background (pid $($p.Id), $workers workers)."
Say "Watch : Get-Content eval\logs\prune.log -Wait"
Say "Stop  : Stop-Process -Id $($p.Id)"
