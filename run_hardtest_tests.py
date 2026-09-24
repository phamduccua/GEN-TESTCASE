"""
Chấm bài nộp trên bộ test của HARDTESTGEN — baseline thứ hai, song song với
run_dataset_tests.py (Code-Contests-Plus).

Nguồn test: hardtestgen/hardtests_codeforces_testcases.parquet — mỗi bài một mảng
`test_cases` gồm cặp {input, output}, khóa là cột `pid` dạng `codeforces_1077_e`.

    test tự sinh (bench_out/)            ─┐
    test contest+ (bench_out_dataset/)   ─┼─ cùng tập bài nộp, cùng máy chấm, cùng
    test HardTestGen (bench_hardtestgen/)─┘  oracle → bộ nào bắt nhiều lời giải sai hơn?

Toàn bộ phần chấm dùng lại nguyên hàm của run_dataset_tests (build_tests /
run_problem): khác biệt duy nhất là parquet nguồn, cách chuẩn hóa id, và thư mục
ghi ra. Giữ chung mã chấm là có chủ đích — hai baseline mà lệch nhau ở khâu chấm
thì con số không so được.

Cách chạy (nên đặt USE_LOCAL_JUDGE=1 để dùng container cục bộ):
    USE_LOCAL_JUDGE=1 python run_hardtest_tests.py
    USE_LOCAL_JUDGE=1 python run_hardtest_tests.py --match-dir bench_out --workers 6
    USE_LOCAL_JUDGE=1 python run_hardtest_tests.py --ids 1029_C --max-tests 50
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
from pathlib import Path

import pandas as pd

from pipelines.dataset import load_problems
from pipelines.benchmark import aggregate, save_json, set_extra_unmeasurable
from run_dataset_tests import run_problem            # tái dùng nguyên khâu chấm

ROOT = Path(__file__).parent
DEFAULT_XLSX = ROOT / "đata.xlsx"
DEFAULT_DATASET = ROOT
DEFAULT_TESTS = ROOT / "hardtestgen" / "hardtests_codeforces_testcases.parquet"
# Thư mục riêng cho baseline HardTestGen. Nó PHẢI ĐƯỢC MOUNT vào container
# (local_judge.MOUNTS: bench_hardtestgen -> /data_hardtest) thì oracle mới đọc
# được input ghi ở đây; chưa mount thì oracle nhận input rỗng và hỏng sạch. Tạo
# lại container bằng:
#   docker rm -f tcgen-judge
#   docker run -d --name tcgen-judge --network none --memory 4g \
#       $(python -c "import local_judge;print(' '.join(local_judge.mount_flags()))") tcgen-judge
DEFAULT_OUT = ROOT / "bench_hardtestgen"

for _stream in (sys.stdout, sys.stderr):
    if (_stream.encoding or "").lower().replace("-", "") != "utf8":
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _hard_exit(signum, frame):
    print("\nĐã dừng (Ctrl+C).", file=sys.stderr, flush=True)
    os._exit(130)


signal.signal(signal.SIGINT, _hard_exit)


_PID = re.compile(r"^codeforces[_-]?", re.I)


def norm_pid(raw) -> str:
    """
    'codeforces_1077_e' -> '1077_E'.

    HardTestGen đánh khóa bằng `pid` có tiền tố nguồn và chữ cái viết thường, còn
    Problem.id (từ đata.xlsx) là '1077_E'. Không chuẩn hóa thì không bài nào khớp
    và script im lặng chấm 0 bài.
    """
    s = _PID.sub("", str(raw or "").strip())
    return re.sub(r"[^A-Za-z0-9_]", "", s).upper()


def load_hardtests(parquet_path: Path) -> dict[str, list[dict]]:
    """id chuẩn hóa → danh sách {input, output} từ parquet HardTestGen."""
    df = pd.read_parquet(parquet_path)
    key = "pid" if "pid" in df.columns else "id"
    return {norm_pid(r[key]): list(r["test_cases"]) for _, r in df.iterrows()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm bài nộp trên bộ test HardTestGen")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--tests", default=str(DEFAULT_TESTS), help="parquet chứa test HardTestGen")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ids", default="", help="danh sách id cách nhau bởi dấu phẩy")
    ap.add_argument("--max-tests", type=int, default=0, help="0 = dùng tất cả test của bài")
    ap.add_argument("--max-correct", type=int, default=50)
    ap.add_argument("--max-incorrect", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-sample-gate", action="store_true")
    ap.add_argument("--exclude-nzec", action="store_true", default=False,
                    help="loại bài nộp ĐÚNG bị Runtime Error (NZEC) khỏi ma trận")
    ap.add_argument("--match-dir", default="",
                    help="thư mục chứa verdicts.json của lượt test TỰ SINH (vd bench_out). "
                         "Có thì chấm ĐÚNG các bài nộp đã chấm ở đó thay vì lấy mẫu lại — "
                         "để so sánh cùng tập bài nộp trên các bộ test. Ví dụ: "
                         "--match-dir bench_out")
    args = ap.parse_args()

    if args.exclude_nzec:
        set_extra_unmeasurable(("Runtime Error",))
        print("[cấu hình] Bài nộp ĐÚNG bị Runtime Error (NZEC) → EXCLUDED.")

    hardtests = load_hardtests(Path(args.tests))
    print(f"Bộ test HardTestGen: {len(hardtests)} bài trong {Path(args.tests).name}")

    only = [x for x in args.ids.split(",") if x.strip()] or None
    problems, _ = load_problems(args.xlsx, args.dataset, only_ids=only)
    # Chỉ chấm bài có mặt ở CẢ hai: có bài nộp (xlsx×dataset) VÀ có test HardTestGen.
    problems = [p for p in problems if p.id in hardtests]
    if not problems:
        print("Không bài nào vừa có bài nộp vừa có test HardTestGen.")
        return
    print(f"Chấm {len(problems)} bài\n")

    out_root = Path(args.out)
    per_problem: list[dict] = []
    for i, p in enumerate(problems, 1):
        print(f"[{i}/{len(problems)}] {p.id} — {p.title}  "
              f"({len(p.correct)} correct / {len(p.incorrect)} incorrect, "
              f"checker={p.checker_kind}, {len(hardtests[p.id])} test)")
        try:
            rec = run_problem(p, hardtests[p.id], out_root, args,
                              subdir="hardtest",
                              source="hardtestgen_inputs / oracle_outputs")
        except Exception as e:
            import traceback
            rec = {"id": p.id, "status": "crashed", "error": f"{type(e).__name__}: {e}"[:400]}
            print("  [crash]", traceback.format_exc()[-400:])
        per_problem.append(rec)
        if rec.get("status") == "ok":
            c = rec["confusion"]
            print(f"  → TP={c['TP']} TN={c['TN']} FP={c['FP']} FN={c['FN']}"
                  + (f" (loại {c['excluded']})" if c.get("excluded") else "")
                  + f"  P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}")
        else:
            print(f"  → {rec['status']}: {rec.get('error', '')[:160]}")
        save_json({"aggregate": aggregate(per_problem), "problems": per_problem},
                  out_root / "results.json")

    agg = aggregate(per_problem)
    micro = agg["micro"]
    print("\n" + "=" * 64)
    print(f"BASELINE — bộ test HardTestGen")
    print(f"  Đã chấm {agg['problems_scored']}/{agg['problems_total']} bài")
    print(f"  TP={micro['TP']}  TN={micro['TN']}  FP={micro['FP']}  FN={micro['FN']}")
    print(f"  micro : P={micro['precision']:.4f}  R={micro['recall']:.4f}  F1={micro['f1']:.4f}")
    print(f"  kill-rate={micro['kill_rate']:.4f} (lời giải sai bị bắt)")
    print(f"\nKết quả: {out_root / 'results.json'}")


if __name__ == "__main__":
    main()
