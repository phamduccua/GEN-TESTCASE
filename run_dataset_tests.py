"""
Chấm bài nộp trên BỘ TEST CHÍNH THỨC của Code-Contests-Plus.

Nguồn test: codecontest+/codeforces_testcases_5x.parquet — mỗi bài một mảng
`test_cases` gồm cặp {input, output} (đã có đáp án đúng). Đây là bộ test GỐC của
đề, dùng làm BASELINE để đối chiếu với bộ test do pipeline tự sinh:

    test tự sinh (bench_out/)      ─┐
                                    ├─ so cùng một tập bài nộp, cùng máy chấm
    test chính thức (parquet này)  ─┘   → bộ nào bắt được nhiều lời giải sai hơn?

Khác với run_benchmark: KHÔNG sinh test, KHÔNG gọi LLM, KHÔNG cần oracle — đáp án
đã có sẵn trong parquet. Chỉ biên dịch + chạy bài nộp rồi so token.

Cách chạy (nên đặt USE_LOCAL_JUDGE=1 để dùng container cục bộ):
    USE_LOCAL_JUDGE=1 python run_dataset_tests.py
    USE_LOCAL_JUDGE=1 python run_dataset_tests.py --ids 1029_C,1073_B --workers 6
    USE_LOCAL_JUDGE=1 python run_dataset_tests.py --max-tests 50 --max-correct 50
"""

from __future__ import annotations

import argparse
import inspect
import os
import signal
import sys
from pathlib import Path

import pandas as pd

from pipelines.dataset import Problem, load_problems
from pipelines.benchmark import (
    Testcase, aggregate, confusion, judge_pool, sample_gate, save_json,
    set_extra_unmeasurable,
)
from pipelines.execution import run_batch
from run_benchmark import sample_submissions, load_judged_labels  # tái dùng

ROOT = Path(__file__).parent
DEFAULT_XLSX = ROOT / "đata.xlsx"
DEFAULT_DATASET = ROOT
DEFAULT_TESTS = ROOT / "codecontest+" / "codeforces_testcases_5x.parquet"
# Thư mục riêng cho baseline, tách khỏi test tự sinh. Nó ĐƯỢC MOUNT vào container
# (local_judge.MOUNTS: bench_out_dataset -> /data_dataset), nên input ghi ở đây
# container đọc được. Nếu chưa mount thì oracle sẽ nhận input rỗng và hỏng sạch —
# nhớ tạo lại container bằng: docker run ... $(python -c "import local_judge,shlex;print(' '.join(local_judge.mount_flags()))")
DEFAULT_OUT = ROOT / "bench_out_dataset"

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


def load_official_tests(parquet_path: Path) -> dict[str, list[dict]]:
    """id → danh sách {input, output} từ parquet."""
    df = pd.read_parquet(parquet_path)
    return {str(r["id"]): list(r["test_cases"]) for _, r in df.iterrows()}


def build_tests(problem: Problem, cases: list[dict], out_root: Path,
                max_tests: int, subdir: str = "dataset") -> tuple[list[Testcase], int]:
    """
    Lấy INPUT chính thức từ parquet, chạy ORACLE sinh ra OUTPUT, trả về Testcase.

    KHÔNG dùng trường `output` có sẵn trong parquet. Toàn bộ pipeline định nghĩa
    "đáp án đúng = thứ oracle (cột ground-truth trong xlsx) sinh ra"; baseline này
    phải theo đúng định nghĩa đó thì mới so sánh công bằng với bộ test tự sinh —
    nếu một bên chấm theo output parquet, một bên theo oracle, thì lệch nhau là do
    nguồn đáp án chứ không phải do sức mạnh bộ test.

    Test nào oracle KHÔNG giải được (RE/TLE) bị bỏ: không có đáp án đúng thì không
    chấm được, giữ lại chỉ tạo FP/FN giả.
    """
    tdir = out_root / problem.id / subdir
    tdir.mkdir(parents=True, exist_ok=True)
    if max_tests and max_tests > 0:
        cases = cases[:max_tests]

    inputs = [str(tc.get("input", "")) for tc in cases]
    input_paths = []
    for i, inp in enumerate(inputs):
        ip = tdir / f"input_{i}.txt"
        # newline="": giữ nguyên "\n". Mặc định trên Windows đổi thành "\r\n", và
        # input() của Python trong container Linux giữ lại "\r" → lời giải đúng
        # thành WA (đo trên 1109_B: ~32 FP giả).
        ip.write_text(inp, encoding="utf-8", newline="")
        input_paths.append(str(ip))

    # ---- Chạy oracle sinh output ----
    tl = max(1.0, problem.time_limit_ms / 1000.0 * 2.0)
    mem = max(65536, problem.memory_limit_mb * 1024)
    # Truyền input qua ĐƯỜNG DẪN nếu máy chấm hỗ trợ (container cục bộ) — tránh
    # nhồi hàng trăm MB test vào JSON. Judge0 từ xa không có tham số đó thì lùi về
    # truyền nội dung.
    if "stdin_paths" in inspect.signature(run_batch).parameters:
        # `inputs` vẫn truyền làm DỰ PHÒNG: nếu đường dẫn nằm ngoài vùng mount và
        # không dịch được sang container, run_batch lùi về truyền nội dung thay vì
        # chạy rỗng.
        oracle_res = run_batch(problem.oracle_code, problem.oracle_language_id, inputs,
                               cpu_time_limit=tl, memory_limit_kb=mem,
                               stdin_paths=input_paths)
    else:
        oracle_res = run_batch(problem.oracle_code, problem.oracle_language_id, inputs,
                               cpu_time_limit=tl, memory_limit_kb=mem)

    tests: list[Testcase] = []
    oracle_fail = 0
    for i, (inp, res) in enumerate(zip(inputs, oracle_res)):
        if not res.get("ok", False):
            oracle_fail += 1
            continue
        out = res.get("stdout", "")
        op = tdir / f"output_{i}.txt"
        op.write_text(out, encoding="utf-8", newline="")
        tests.append(Testcase(name=f"{subdir}/{i}", input=inp, expected=out,
                              input_path=input_paths[i], expected_path=str(op)))
    return tests, oracle_fail


def run_problem(problem: Problem, cases: list[dict], out_root: Path, args,
                subdir: str = "dataset",
                source: str = "codecontest+_official_inputs / oracle_outputs") -> dict:
    """
    Chấm hai tập bài nộp của một bài trên một bộ test CÓ SẴN.

    `subdir`/`source` để dùng lại nguyên hàm này cho baseline khác (HardTestGen —
    xem run_hardtest_tests.py): chỉ đổi chỗ ghi test và nhãn nguồn, còn cách lấy
    đáp án (oracle), cách khớp tập bài nộp và cách chấm giữ y nguyên — có vậy hai
    baseline mới so được với nhau.
    """
    record: dict = {
        "id": problem.id, "title": problem.title, "status": "ok",
        "checker_kind": problem.checker_kind,
        "source": source,
    }

    tests, oracle_fail = build_tests(problem, cases, out_root, args.max_tests, subdir)
    record["n_tests"] = len(tests)
    record["oracle_failed_on"] = oracle_fail   # test bị bỏ vì oracle không giải được
    if oracle_fail:
        print(f"  [oracle] {oracle_fail} test bị bỏ vì oracle không sinh được đáp án")
    if not tests:
        record["status"] = "no_tests"
        return record

    # CÙNG tập bài nộp với lượt test tự sinh — điều kiện để so sánh công bằng.
    #
    # Nếu --match-dir trỏ tới thư mục có verdicts.json của lượt test tự sinh, ta
    # lấy CHÍNH các nhãn đã chấm ở đó (correct_132_cpp, incorrect_045_py3, ...) rồi
    # chấm đúng chúng trên bộ contest+. Lấy mẫu lại (dù cùng seed) không đảm bảo
    # trùng, vì run_benchmark tách heldout còn ở đây thì không — hai bên có thể
    # chọn khác tập, và lúc đó chênh lệch kill-rate là do TẬP BÀI NỘP khác nhau
    # chứ không phải do sức mạnh bộ test.
    match_labels: set[str] | None = None
    if args.match_dir:
        gen_dir = Path(args.match_dir) / problem.id
        match_labels = load_judged_labels(gen_dir)
        if not match_labels:
            record["status"] = "no_match_verdicts"
            record["note"] = f"không có verdicts.json ở {gen_dir} — chạy test tự sinh trước"
            return record

    if match_labels is not None:
        correct = [s for s in problem.correct if s.label in match_labels]
        incorrect = [s for s in problem.incorrect if s.label in match_labels]
        record["matched"] = {
            "from": str(Path(args.match_dir) / problem.id / "verdicts.json"),
            "requested": len(match_labels),
            "found": len(correct) + len(incorrect),
            "missing": sorted(match_labels - {s.label for s in correct + incorrect}),
        }
    else:
        correct = sample_submissions(problem.correct, args.max_correct, args.seed)
        incorrect = sample_submissions(problem.incorrect, args.max_incorrect, args.seed)
    record["sampled"] = {"correct": len(correct), "incorrect": len(incorrect)}
    if not correct and not incorrect:
        record["status"] = "no_submissions"
        return record

    # Cổng test mẫu: loại bài nộp mà môi trường của ta không tái lập được (guard
    # gỡ lỗi, thư viện thiếu) trước khi chúng thành FP oan. Test mẫu lấy từ chính
    # bộ chính thức — test đầu tiên là ca nhỏ nhất, hợp lý để làm mốc tái lập.
    gate: dict[str, bool] = {}
    if not args.no_sample_gate and tests:
        s_in, s_out = tests[0].input, tests[0].expected
        gate = sample_gate(correct + incorrect, s_in, s_out, problem, args.workers)
        env_broken = [s.label for s in correct if gate.get(s.label) is False]
        correct = [s for s in correct if gate.get(s.label) is not False]
        record["sample_gate"] = {"applied": True, "excluded_correct": env_broken}

    print(f"  chấm {len(correct)} đúng + {len(incorrect)} sai trên {len(tests)} test {subdir}")
    verdicts = (judge_pool(correct, tests, problem, args.workers, progress="lời giải ĐÚNG")
                + judge_pool(incorrect, tests, problem, args.workers, progress="lời giải SAI"))

    record["confusion"] = confusion(verdicts)
    record["false_alarms"] = [
        {"label": v.label, "status": v.status, "failed_on": v.failed_on}
        for v in verdicts if v.cell == "FP"
    ]
    record["missed"] = [v.label for v in verdicts if v.cell == "FN"]
    record["excluded"] = [
        {"label": v.label, "status": v.status}
        for v in verdicts if v.cell == "EXCLUDED"
    ]
    save_json(record, out_root / problem.id / "result.json")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm bài nộp trên bộ test chính thức Code-Contests-Plus")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--tests", default=str(DEFAULT_TESTS), help="parquet chứa test chính thức")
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
                         "để so sánh cùng tập bài nộp trên hai bộ test. Ví dụ: "
                         "--match-dir bench_out")
    args = ap.parse_args()

    if args.exclude_nzec:
        set_extra_unmeasurable(("Runtime Error",))
        print("[cấu hình] Bài nộp ĐÚNG bị Runtime Error (NZEC) → EXCLUDED.")

    official = load_official_tests(Path(args.tests))
    print(f"Bộ test chính thức: {len(official)} bài trong {Path(args.tests).name}")

    only = [x for x in args.ids.split(",") if x.strip()] or None
    problems, _ = load_problems(args.xlsx, args.dataset, only_ids=only)
    # Chỉ chấm bài có mặt ở CẢ hai: có bài nộp (xlsx×dataset) VÀ có test chính thức.
    problems = [p for p in problems if p.id in official]
    if not problems:
        print("Không bài nào vừa có bài nộp vừa có test chính thức.")
        return
    print(f"Chấm {len(problems)} bài\n")

    out_root = Path(args.out)
    per_problem: list[dict] = []
    for i, p in enumerate(problems, 1):
        print(f"[{i}/{len(problems)}] {p.id} — {p.title}  "
              f"({len(p.correct)} correct / {len(p.incorrect)} incorrect, "
              f"checker={p.checker_kind}, {len(official[p.id])} test)")
        try:
            rec = run_problem(p, official[p.id], out_root, args)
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
    print(f"BASELINE — bộ test chính thức Code-Contests-Plus")
    print(f"  Đã chấm {agg['problems_scored']}/{agg['problems_total']} bài")
    print(f"  TP={micro['TP']}  TN={micro['TN']}  FP={micro['FP']}  FN={micro['FN']}")
    print(f"  micro : P={micro['precision']:.4f}  R={micro['recall']:.4f}  F1={micro['f1']:.4f}")
    print(f"  kill-rate={micro['kill_rate']:.4f} (lời giải sai bị bắt)")
    print(f"\nKết quả: {out_root / 'results.json'}")


if __name__ == "__main__":
    main()
