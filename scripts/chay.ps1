# CHẠY thực nghiệm: bật Docker Desktop -> chat2api -> tcgen-judge -> run_experiment.py (nền).
# Chạy lại bao nhiêu lần cũng được: mọi bước đều tiếp tục từ chỗ đã dừng.
$ErrorActionPreference = "Continue"   # lỗi của docker (stderr) không được làm sập script
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
# datasets tự import torch (kèm DLL CUDA) nếu có cài -> cạn pagefile khi Docker vừa bật. Pipeline không cần torch.
$env:USE_TORCH = "0"
$env:USE_TF = "0"
$Eval = Join-Path $Root "eval"
$Logs = Join-Path $Eval "logs"
New-Item -ItemType Directory -Force $Logs | Out-Null
$PidFile = Join-Path $Eval "run.pid"

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

# Đã có một lượt đang chạy thì không chạy chồng.
if (Test-Path $PidFile) {
    $old = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
        Say "Thực nghiệm ĐANG chạy (pid $old). Xem tiến độ: python run_experiment.py --status"
        exit 0
    }
    Remove-Item $PidFile -Force
}

# 1. Docker Desktop
function DockerUp { docker info *> $null; return ($LASTEXITCODE -eq 0) }
if (-not (DockerUp)) {
    Say "Bật Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (DockerUp)) {
        if ((Get-Date) -gt $deadline) { Say "Docker không lên sau 5 phút - dừng."; exit 1 }
        Start-Sleep -Seconds 5
    }
}
Say "Docker sẵn sàng."

# 2. chat2api (container có sẵn). Cổng 5005 đã có dịch vụ (vd. container khác tên như
#    chat2api-old) thì dùng luôn, không bật container "chat2api" để khỏi tranh cổng.
if (Test-NetConnection localhost -Port 5005 -InformationLevel Quiet -WarningAction SilentlyContinue) {
    Say "Cổng 5005 đã có LLM endpoint - dùng luôn."
} else {
    docker start chat2api *> $null
    if ($LASTEXITCODE -ne 0) { Say "Không bật được container chat2api."; exit 1 }
    Say "chat2api đã bật."
}

# 3. tcgen-judge: tập mount phải ĐÚNG như local_judge.MOUNTS; lệch thì dựng lại container.
# So cả NGUỒN lẫn đích: chuyển thư mục dự án sang ổ khác thì container phải dựng lại.
$want = (python -c "import os, local_judge; print('|'.join(sorted(os.path.normcase(os.path.abspath(h)) + '>' + c for h, c in local_judge.MOUNTS)))").Trim()
$have = docker inspect tcgen-judge -f "{{range .Mounts}}{{.Source}}>{{.Destination}}|{{end}}" 2>$null
$haveSorted = (($have -split "\|" | Where-Object { $_ } | ForEach-Object { $s, $d = $_ -split ">", 2; $s.ToLower() + ">" + $d } | Sort-Object) -join "|")
if ($LASTEXITCODE -ne 0 -or $haveSorted -ne $want) {
    Say "Tạo container tcgen-judge (mount eval/)..."
    docker rm -f tcgen-judge *> $null
    $flags = (python -c "import local_judge; print(' '.join(local_judge.mount_flags()))").Split(" ")
    # unless-stopped: Docker Desktop khởi động lại (crash, thiếu RAM) thì máy chấm tự bật
    # theo như chat2api; DUNG.bat dừng chủ động thì vẫn tắt.
    docker run -d --name tcgen-judge --network none --memory 6g --restart unless-stopped @flags tcgen-judge | Out-Null
    if ($LASTEXITCODE -ne 0) { Say "Không tạo được tcgen-judge (đã build image chưa? docker build -t tcgen-judge ./docker)"; exit 1 }
} else {
    docker start tcgen-judge *> $null
}
Say "tcgen-judge đã bật."

# 4. chờ chat2api nhận kết nối
$deadline = (Get-Date).AddMinutes(2)
while (-not (Test-NetConnection localhost -Port 5005 -InformationLevel Quiet -WarningAction SilentlyContinue)) {
    if ((Get-Date) -gt $deadline) { Say "chat2api không mở cổng 5005."; exit 1 }
    Start-Sleep -Seconds 3
}

# 5. bộ điều phối chạy nền; log ở eval/logs/run_experiment.log
$log = Join-Path $Logs "run_experiment.log"
$p = Start-Process python -ArgumentList "-u", "run_experiment.py" -WorkingDirectory $Root `
     -RedirectStandardOutput $log -RedirectStandardError (Join-Path $Logs "run_experiment.err.log") `
     -WindowStyle Hidden -PassThru
Set-Content -Path $PidFile -Value $p.Id
Say "Đã chạy thực nghiệm ở nền (pid $($p.Id))."
Say "Theo dõi : Get-Content eval\logs\run_experiment.log -Wait"
Say "Tiến độ  : python run_experiment.py --status"
Say "Dừng     : DUNG.bat"
