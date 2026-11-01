# CHẠY vòng judge + feedback (bài tập trên lớp — feedback_round.py) ở nền, TÁCH khỏi
# Claude Code: chạy dưới shell của Claude Code thì nó bị tự dừng khi RAM vật lý thấp
# (17/10/2026 dừng 3 lần dù commit còn 6 GB). Chốt bộ nhớ nằm trong feedback_round.py
# (--min-free-gb): commit trống thấp thì tự chờ trước khi chấm bài mới.
# Chạy lại bao nhiêu lần cũng được: kết quả đã chấm nằm trong bộ đệm eval/runs/.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$env:USE_TORCH = "0"
$env:USE_TF = "0"
$Out = Join-Path $Root "feedback_class"
New-Item -ItemType Directory -Force $Out | Out-Null
$PidFile = Join-Path $Out "judge.pid"

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

if (Test-Path $PidFile) {
    $old = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
        Say "Vòng judge ĐANG chạy (pid $old). Log: feedback_class\_run_all.log"
        exit 0
    }
    Remove-Item $PidFile -Force
}

$workers = if ($args.Count -ge 1) { $args[0] } else { "1" }
$p = Start-Process python -ArgumentList "-u", "feedback_round.py", "--workers", $workers, "--limit", "100",
     "--suites", "ours,codecontests_o", "--min-free-gb", "1.5" -WorkingDirectory $Root `
     -RedirectStandardOutput (Join-Path $Out "_run_all.log") `
     -RedirectStandardError (Join-Path $Out "_run_all.err.log") -WindowStyle Hidden -PassThru
Set-Content -Path $PidFile -Value $p.Id
Say "Đã chạy vòng judge ở nền (pid $($p.Id), $workers luồng)."
Say "Theo dõi : Get-Content feedback_class\_run_all.log -Wait"
Say "Dừng     : Stop-Process -Id $($p.Id)"
