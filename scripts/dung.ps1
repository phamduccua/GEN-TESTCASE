# DỪNG thực nghiệm: giết bộ điều phối + mọi tiến trình con, rồi tắt tcgen-judge và chat2api.
# Dữ liệu đã xong được giữ nguyên; CHAY.bat lần sau chạy tiếp từ đó.
$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "eval\run.pid"

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

if (Test-Path $PidFile) {
    $id = Get-Content $PidFile
    if ($id -and (Get-Process -Id $id -ErrorAction SilentlyContinue)) {
        taskkill /PID $id /T /F | Out-Null       # /T: cả cây tiến trình con (sinh, tải, chấm)
        Say "Đã dừng bộ điều phối (pid $id) và các tiến trình con."
    } else {
        Say "Không có tiến trình nào đang chạy."
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
} else {
    Say "Không có tiến trình nào đang chạy."
}

# Tiến trình đang chạy bên trong container (bài nộp dở) sẽ chết theo container.
docker stop tcgen-judge *> $null
docker stop chat2api *> $null
Say "Đã tắt tcgen-judge và chat2api (Docker Desktop vẫn mở)."
