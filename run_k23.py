"""
Thực nghiệm k = 2 / k = 3 test mỗi họ (bộ x2, x3) so với CodeContests-O, rồi lọc bộ rút gọn.

Trên các bài ở eval/k23_ids.txt (45 bài đã chấm xong cả ours lẫn codecontests_o ở vòng
judge pool lớn 150 S+ / 150 S−):
  1. sinh   : generator/validator đã lưu ở eval/ours → eval/x2, eval/x3; không gọi LLM
  2. chấm   : feedback_round.py --phase judge, cùng pool lớn; x2 cắt 2 tệp/họ, x3 cắt 3.
              ours và codecontests_o đã có kết quả trong đệm nên không chấm lại
  3. rút gọn: prune_suite.py bỏ test không loại được S− nào → eval/suites/x2_rutgon, x3_rutgon
  4. báo cáo: eval/judge_bigpool_compare.md (x2/x3/rút gọn vs CC-O), eval/prune_summary_x*_rutgon.json

Chạy qua CHAY_K23.bat (nền). Mọi bước đều chạy tiếp được: bài đã sinh / đã chấm được bỏ qua.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"
LOGS = EVAL / "logs"
IDS = (EVAL / "k23_ids.txt").read_text(encoding="utf-8").strip()
KS = {"x2": 2, "x3": 3}
JUDGE_WORKERS = "3"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def py(script: str, *args: str, log_name: str) -> subprocess.Popen:
    LOGS.mkdir(parents=True, exist_ok=True)
    fh = open(LOGS / f"{log_name}.log", "a", encoding="utf-8")
    fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {script} {' '.join(args)}\n")
    fh.flush()
    return subprocess.Popen([sys.executable, "-u", str(ROOT / script), *args], cwd=ROOT,
                            stdout=fh, stderr=subprocess.STDOUT)


def main() -> None:
    ids = IDS.split(",")
    log(f"{len(ids)} bài, bộ {KS}")

    log("Bước 1: sinh k=2,3 từ generator đã lưu (không LLM)")
    rc = py("reuse_generators.py", "--ids", IDS, log_name="k23_gen_reuse").wait()
    if rc != 0:
        sys.exit(f"DỪNG: sinh lỗi (mã {rc}) — xem eval/logs/k23_gen_reuse.log")
    log("  sinh: XONG")

    gen = ",".join(f"{n}:{k}" for n, k in KS.items())
    log("Bước 2: chấm x2, x3 trên pool lớn (ours, codecontests_o lấy từ đệm)")
    rc = py("feedback_round.py", "--phase", "judge", "--ids", IDS, "--suites", "ours,codecontests_o",
            "--gen-suites", gen, "--workers", JUDGE_WORKERS, "--min-free-gb", "1.5",
            log_name="k23_judge").wait()
    if rc != 0:
        sys.exit(f"DỪNG: chấm lỗi (mã {rc}) — xem eval/logs/k23_judge.log")

    log("Bước 3: bộ rút gọn (bỏ test không loại được S− nào)")
    for n, k in KS.items():
        rc = py("prune_suite.py", "--suite", n, "--k", str(k), "--out-suite", f"{n}_rutgon",
                "--ids", IDS, "--workers", JUDGE_WORKERS, log_name=f"k23_prune_{n}").wait()
        log(f"  {n}_rutgon: mã {rc}")
        if rc != 0:
            sys.exit(f"DỪNG: rút gọn {n} lỗi — xem eval/logs/k23_prune_{n}.log")

    log("Bước 4: bảng so sánh")
    # --report-only chỉ đọc kết quả judge: liệt kê bộ rút gọn ở --gen-suites để chúng
    # đứng phía "bộ ta" và được so với codecontests_o.
    rc = py("feedback_round.py", "--report-only", "--ids", IDS, "--suites", "ours,codecontests_o",
       "--gen-suites", gen + "," + ",".join(f"{n}_rutgon:0" for n in KS),
       log_name="k23_report").wait()
    if rc != 0:
        sys.exit(f"DỪNG: báo cáo lỗi (mã {rc}) — xem eval/logs/k23_report.log")
    log(f"XONG. Xem {EVAL / 'judge_bigpool_compare.md'} và eval/prune_summary_x*_rutgon.json")


if __name__ == "__main__":
    main()
