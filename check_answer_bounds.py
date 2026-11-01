"""
Kiểm tra lại các bài ĐÃ SINH theo cam kết về ĐÁP ÁN của đề (thêm 16/10/2026).

Pha sinh trước ngày đó chỉ kiểm INPUT bằng validator, nên có thể giữ test mà đáp án
vượt cam kết của đề (1011_C: "nhiên liệu ≤ 10^9", test sinh ra có đáp án ~10^38 → các
lời giải đúng bất đồng). Script này, cho từng bài trong eval/ours/:
  1. trích answer_bounds từ đề (prompt constraint_extraction mới) — ghi vào
     constraints.json của bài nếu chưa có;
  2. nếu có cam kết: chạy oracle trên mọi test của bài, liệt kê test vi phạm;
  3. --drop: bỏ TỪNG test vi phạm bằng cách đổi tên input_k.txt → _rejected_input_k.txt
     (scan_suite chỉ đọc input_*.txt nên test bị bỏ khỏi bộ; không xoá, đổi tên lại là
     khôi phục). Đúng như pha sinh mới làm (main.py loại test vi phạm ngay khi sinh).

Giới hạn: chỉ bắt được khi ORACLE in ra giá trị vi phạm. Oracle dựa vào cam kết (vd.
1011_C in -1 khi đáp án > 10^9) thì test trông hợp lệ — trường hợp đó do ngưỡng đồng
thuận 75% lúc chấm xử lý (pipelines/consensus.py MIN_AGREEMENT).

Cách chạy (cần tcgen-judge + LLM):
    python check_answer_bounds.py              # chỉ báo cáo
    python check_answer_bounds.py --drop       # báo cáo + bỏ các test vi phạm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipelines.analysis import answer_bound_violation, extract_constraints
from pipelines.dataset import load_problems_by_id
from pipelines.execution import run_batch
from pipelines.suites import scan_suite

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def bounds_of(pid: str, statement: str) -> list[dict]:
    """answer_bounds của bài: lấy từ constraints.json nếu đã có, không thì trích rồi ghi vào."""
    path = EVAL / "ours" / pid / "constraints.json"
    cons = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "answer_bounds" not in cons:
        fresh = extract_constraints(statement)
        if fresh.get("_error"):
            raise RuntimeError(f"trích ràng buộc lỗi: {fresh['_error']}")
        cons["answer_bounds"] = fresh.get("answer_bounds") or []
        path.write_text(json.dumps(cons, ensure_ascii=False, indent=2), encoding="utf-8")
    return cons["answer_bounds"]


def check(pid: str) -> list[tuple[str, str]]:
    pool = json.loads((EVAL / "pools" / f"{pid}.json").read_text(encoding="utf-8"))
    (p,), _ = load_problems_by_id(str(ROOT), [pid], {pid: pool["oracle"]["label"]},
                                  with_submissions=False)
    bounds = bounds_of(pid, p.description)
    if not bounds:
        return []
    tests = scan_suite(EVAL / "ours" / pid)
    bad = []
    for start in range(0, len(tests), 50):
        part = tests[start:start + 50]
        res = run_batch(p.oracle_code, p.oracle_language_id, [], cpu_time_limit=pool["time_limit_s"],
                        memory_limit_kb=pool["memory_limit_kb"],
                        stdin_paths=[t.input_path for t in part], timeout=len(part) * 30 + 180)
        for t, r in zip(part, res):
            if r.get("ok") and (why := answer_bound_violation(r.get("stdout") or "", bounds)):
                bad.append((t.name, why))
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="Kiểm tra bài đã sinh theo cam kết về đáp án của đề")
    ap.add_argument("--ids", default="", help="mặc định: mọi bài đã sinh xong")
    ap.add_argument("--drop", action="store_true",
                    help="bỏ test vi phạm (đổi tên thành _rejected_input_*.txt)")
    args = ap.parse_args()
    ids = ([x.strip() for x in args.ids.split(",") if x.strip()] or
           sorted(p.name for p in (EVAL / "ours").iterdir() if (p / "summary.json").exists()))
    from local_judge import container_ready
    ok, msg = container_ready()
    if not ok:
        sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")

    violating = {}
    for n, pid in enumerate(ids, 1):
        try:
            bad = check(pid)
        except Exception as e:
            print(f"[{n}/{len(ids)}] {pid}: LỖI {type(e).__name__}: {e}", flush=True)
            continue
        if bad:
            violating[pid] = bad
            print(f"[{n}/{len(ids)}] {pid}: {len(bad)} test vi phạm cam kết đáp án, vd. "
                  f"{bad[0][0]} — {bad[0][1][:120]}", flush=True)
        else:
            print(f"[{n}/{len(ids)}] {pid}: ổn", flush=True)

    print(f"\n{len(violating)}/{len(ids)} bài có test vi phạm: {sorted(violating)}")
    (EVAL / "answer_bounds_check.json").write_text(
        json.dumps({pid: [list(x) for x in v] for pid, v in violating.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    if args.drop:
        for pid, bad in violating.items():
            for name, _ in bad:
                f = EVAL / "ours" / pid / name
                f.rename(f.with_name("_rejected_" + f.name))
            print(f"  {pid}: bỏ {len(bad)} test")


if __name__ == "__main__":
    main()
