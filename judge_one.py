"""
Chấm MỘT bài tự chọn trên bộ test ĐÃ SINH sẵn trong bench_out/<ID>/.

Chỉ chạy pha chấm — KHÔNG sinh lại test. Dùng khi bạn đã sinh test (bằng
`run_benchmark.py --phase generate` hoặc một lượt --phase all trước đó) và muốn
chấm lại nhanh một bài, hoặc thử đổi tham số chấm (số bài nộp, số luồng) mà không
tốn lại chi phí sinh.

Cách chạy:
    python judge_one.py 1017_E
    python judge_one.py 1017_E --max-correct 50 --max-incorrect 50 --workers 12

Muốn sinh test trước cho đúng bài này:
    python run_benchmark.py --ids 1017_E --phase generate
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

from pipelines.dataset import load_problems
from run_benchmark import (
    run_problem_judge, load_judged_labels,
    DEFAULT_XLSX, DEFAULT_DATASET, DEFAULT_OUT,
)
from pipelines.benchmark import set_extra_unmeasurable

# Windows console cp1252 → ép UTF-8 cho log tiếng Việt.
for _stream in (sys.stdout, sys.stderr):
    if (_stream.encoding or "").lower().replace("-", "") != "utf8":
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _hard_exit(signum, frame):
    """
    Ctrl+C → thoát NGAY, không chờ luồng chấm.

    Việc chấm chạy trong ThreadPoolExecutor; các luồng con kẹt trong lời gọi HTTP
    tới máy chấm nên không nhận được KeyboardInterrupt, và khối `with executor`
    lúc thoát lại gọi shutdown(wait=True) — luồng chính đứng chờ chúng, nhìn như
    treo. os._exit bỏ qua toàn bộ chờ đợi đó và kết thúc tiến trình lập tức.
    """
    print("\nĐã dừng (Ctrl+C).", file=sys.stderr, flush=True)
    os._exit(130)


signal.signal(signal.SIGINT, _hard_exit)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm một bài trên test đã sinh sẵn")
    ap.add_argument("id", help="ID của bài, ví dụ 1017_E")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-correct", type=int, default=50)
    ap.add_argument("--max-incorrect", type=int, default=50)
    ap.add_argument("--max-tests", type=int, default=0, help="0 = dùng tất cả test đã sinh")
    ap.add_argument("--files-per-family", type=int, default=0,
                    help="số tệp DÙNG mỗi family (0 = tất cả đã sinh). Ví dụ đặt 1 để "
                         "chấm với 1 test/trường hợp dù đã sinh 2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42,
                    help="PHẢI trùng seed lúc sinh để phép tách heldout khớp")
    ap.add_argument("--no-sample-gate", action="store_true")
    ap.add_argument("--use-checker-hints", action="store_true", default=False)
    ap.add_argument("--exclude-nzec", action="store_true", default=False,
                    help="loại bài nộp ĐÚNG bị Runtime Error (NZEC) khỏi ma trận "
                         "(EXCLUDED thay vì FP). Bài SAI bị RE vẫn tính TP.")
    ap.add_argument("--rerun", action="store_true",
                    help="chấm lại ĐÚNG các bài nộp đã chấm lần trước (đọc nhãn từ "
                         "verdicts.json) thay vì lấy mẫu lại — để so sánh trước/sau")
    ap.add_argument("--rerun-failed", action="store_true",
                    help="chỉ chấm lại các bài nộp lần trước HỎNG vì máy chấm "
                         "(Submission Error / System Error), bỏ qua các bài đã có "
                         "kết quả hợp lệ")
    args = ap.parse_args()

    if args.exclude_nzec:
        set_extra_unmeasurable(("Runtime Error",))
        print("[cấu hình] Bài nộp ĐÚNG bị Runtime Error (NZEC) → EXCLUDED. "
              "Bài SAI bị RE vẫn tính TP.")

    problems, missing = load_problems(args.xlsx, args.dataset, [args.id])
    if not problems:
        print(f"Không tìm thấy bài {args.id!r} trong xlsx × dataset.")
        if missing:
            print(f"  (id có trong xlsx nhưng thiếu ở dataset: {missing})")
        sys.exit(1)
    problem = problems[0]

    out_root = Path(args.out)
    test_dir = out_root / problem.id
    if not test_dir.exists():
        print(f"Chưa có test cho {problem.id} tại {test_dir}.")
        print(f"Sinh trước bằng: python run_benchmark.py --ids {problem.id} --phase generate")
        sys.exit(1)

    # run_problem_judge cần các trường args mà pha chấm dùng; điền phần còn lại
    # bằng giá trị mặc định của chế độ hai pha (không dev, không eval lúc sinh).
    jargs = SimpleNamespace(
        seed=args.seed,
        dev_fraction=0.0,
        eval_during_generation=False,
        max_dev=0,
        files_per_family=args.files_per_family,
        max_tests=args.max_tests,
        max_correct=args.max_correct,
        max_incorrect=args.max_incorrect,
        workers=args.workers,
        no_sample_gate=args.no_sample_gate,
        use_checker_hints=args.use_checker_hints,
    )

    print(f"Chấm {problem.id} — {problem.title}  "
          f"({len(problem.correct)} correct / {len(problem.incorrect)} incorrect, "
          f"checker={problem.checker_kind})")

    only_labels = None
    if args.rerun or args.rerun_failed:
        only_labels = load_judged_labels(test_dir, only_failed=args.rerun_failed)
        if not only_labels:
            print(f"Không đọc được nhãn nào từ {test_dir / 'verdicts.json'} — "
                  f"{'không có bài nào hỏng vì máy chấm' if args.rerun_failed else 'chưa có lượt chấm trước'}.")
            sys.exit(1)
        kind = "HỎNG vì máy chấm" if args.rerun_failed else "đã chấm lần trước"
        print(f"  chạy lại {len(only_labels)} bài nộp {kind} (theo nhãn, không lấy mẫu lại)")

    rec = run_problem_judge(problem, out_root, jargs, only_labels=only_labels)

    status = rec.get("status")
    if status == "ok":
        c = rec["confusion"]
        print("\n" + "=" * 60)
        print(f"KẾT QUẢ {problem.id}")
        print("=" * 60)
        print(f"  n_tests   : {rec.get('n_tests')}")
        print(f"  TP={c['TP']}  TN={c['TN']}  FP={c['FP']}  FN={c['FN']}"
              + (f"  (loại {c['excluded']})" if c.get("excluded") else ""))
        print(f"  precision : {c['precision']:.4f}")
        print(f"  recall    : {c['recall']:.4f}   (kill-rate: lời giải sai bị bắt)")
        print(f"  F1        : {c['f1']:.4f}")
        if c.get("TP_beyond_sample") is not None:
            print(f"  TP vượt test mẫu của đề: {c['TP_beyond_sample']}/{c['TP']}")
        if c["FP"]:
            print(f"  [!] FP={c['FP']} — kiểm tra tính hợp lệ input trong 'false_alarms'")
        print(f"\n  chi tiết: {test_dir / 'result.json'}")
    else:
        print(f"\n  → {status}: {rec.get('error', rec.get('note', ''))[:200]}")


if __name__ == "__main__":
    main()
