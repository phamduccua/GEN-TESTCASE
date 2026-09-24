"""
Lọc các bài có ORACLE BỊ LỖI trong đata.xlsx và in ra.

Nhiệm vụ DUY NHẤT: chạy oracle (cột ground-truth) trên test mẫu của đề rồi phân
loại. KHÔNG sinh test, KHÔNG chấm bài nộp. Chi phí ~1 lời gọi LLM (trích sample,
có cache) + 1 lời gọi judge mỗi bài.

"Oracle bị lỗi" gồm HAI mức, cố ý tách riêng vì ý nghĩa khác nhau:

  * error          — oracle không biên dịch / chạy lỗi trên chính test mẫu.
                     Chắc chắn hỏng: mọi expected_output sinh từ nó đều vô nghĩa.
  * oracle_suspect — đề chỉ có MỘT đáp án đúng mà oracle ra khác đáp án mẫu.
                     Nghi oracle sai thật, cần xem lại cột ground-truth.

Hai nhóm KHÔNG tính là lỗi oracle, nhưng vẫn in để khỏi hiểu nhầm:

  * multiple_valid_answers — đề nhiều đáp án hợp lệ (special judge). Oracle có thể
                     vẫn ĐÚNG, ta chỉ không chấm được bằng so khớp chuỗi.
  * no_sample      — không trích được test mẫu nên KHÔNG kết luận được gì.

Cách chạy:
    python filter_broken_oracles.py                     # toàn bộ đata.xlsx
    python filter_broken_oracles.py --ids 1017_E,847_J  # vài bài
    python filter_broken_oracles.py --limit 20          # 20 bài đầu
    python filter_broken_oracles.py --json broken.json  # ghi thêm ra JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipelines.analysis import extract_constraints
from pipelines.benchmark import verify_oracle, save_json
from pipelines.dataset import Problem, load_problems

ROOT = Path(__file__).parent
DEFAULT_XLSX = ROOT / "đata.xlsx"
DEFAULT_DATASET = ROOT
DEFAULT_OUT = ROOT / "bench_out"

# Windows console mặc định cp1252 → log tiếng Việt ném UnicodeEncodeError. Ép UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if (_stream.encoding or "").lower().replace("-", "") != "utf8":
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _cached_constraints(problem: Problem, out_root: Path) -> dict:
    """
    Trích ràng buộc + test mẫu, nhớ đệm ở bench_out/_constraints/<ID>.json.

    Dùng chung cache với run_benchmark nên nếu đã tiền kiểm trước đó thì không tốn
    thêm lời gọi LLM nào. KHÔNG tái dùng kết quả hỏng (một lần 429 bị ghi cache sẽ
    khiến bài đó mãi mang trạng thái no_sample).
    """
    cache = out_root / "_constraints" / f"{problem.id}.json"
    if cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if not cached.get("_error"):
                return cached
        except json.JSONDecodeError:
            pass
    constraints = extract_constraints(problem.description)
    if not constraints.get("_error"):
        save_json(constraints, cache)
    return constraints


def _check(problem: Problem, out_root: Path) -> dict:
    """Chạy oracle trên test mẫu đầu tiên của đề, trả về một dòng kết quả."""
    c = _cached_constraints(problem, out_root)
    res = verify_oracle(problem,
                        (c.get("sample_inputs") or [""])[0],
                        (c.get("sample_outputs") or [""])[0])
    return {"id": problem.id, "checker_kind": problem.checker_kind, **res}


# Nhãn -> nhóm hiển thị. error/oracle_suspect là LỖI ORACLE; còn lại chỉ để tham khảo.
def _bucket(row: dict) -> str:
    status = row.get("status")
    if status == "error":
        return "error"
    if status == "mismatch":
        return row.get("likely_cause", "mismatch")   # oracle_suspect | multiple_valid_answers
    if status == "no_sample":
        return "no_sample"
    return "ok"


BROKEN_BUCKETS = ("error", "oracle_suspect")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lọc các bài có oracle bị lỗi trong đata.xlsx")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="thư mục chứa cache _constraints (dùng chung với benchmark)")
    ap.add_argument("--ids", default="", help="danh sách id cách nhau bởi dấu phẩy")
    ap.add_argument("--limit", type=int, default=0, help="chỉ kiểm N bài đầu")
    ap.add_argument("--workers", type=int, default=4,
                    help="số luồng; nút cổ chai là LLM nên để thấp tránh 429")
    ap.add_argument("--json", default="", help="ghi thêm danh sách bài lỗi ra file JSON")
    args = ap.parse_args()

    only_ids = [x.strip() for x in args.ids.split(",") if x.strip()] or None
    problems, missing = load_problems(args.xlsx, args.dataset, only_ids)
    if args.limit:
        problems = problems[:args.limit]
    if not problems:
        print("Không ghép được bài nào từ xlsx × dataset.")
        return

    out_root = Path(args.out)
    print(f"Kiểm oracle của {len(problems)} bài trên test mẫu của đề...")
    if missing:
        print(f"  ({len(missing)} id trong xlsx không có trong dataset, đã bỏ qua)")

    # Nút cổ chai là lời gọi LLM, không phải judge → hạ trần luồng để tránh 429.
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 4))) as ex:
        rows = list(ex.map(lambda p: _check(p, out_root), problems))

    for r in rows:
        r["bucket"] = _bucket(r)

    broken = [r for r in rows if r["bucket"] in BROKEN_BUCKETS]
    suspect_multi = [r for r in rows if r["bucket"] == "multiple_valid_answers"]
    no_sample = [r for r in rows if r["bucket"] == "no_sample"]
    ok = [r for r in rows if r["bucket"] == "ok"]

    # ---- In kết quả ----
    print("\n" + "=" * 68)
    print(f"ORACLE BỊ LỖI: {len(broken)}/{len(rows)} bài")
    print("=" * 68)
    if broken:
        for r in sorted(broken, key=lambda r: (r["bucket"], r["id"])):
            if r["bucket"] == "error":
                detail = r.get("detail", "?")
                print(f"  [error ]  {r['id']:12}  oracle chạy lỗi: {detail}")
            else:
                print(f"  [suspect] {r['id']:12}  đề một đáp án, oracle ra khác đáp án mẫu")
    else:
        print("  (không có bài nào — mọi oracle chạy đúng trên test mẫu)")

    # Hai nhóm KHÔNG kết luận được là lỗi — in để khỏi hiểu nhầm thành 'ok'.
    if suspect_multi:
        print(f"\nKHÔNG kết luận — đề nhiều đáp án hợp lệ (special judge): {len(suspect_multi)} bài")
        print(f"  {', '.join(r['id'] for r in sorted(suspect_multi, key=lambda r: r['id']))}")
        print("  ^ oracle có thể vẫn ĐÚNG, chỉ không chấm được bằng so khớp chuỗi")
    if no_sample:
        print(f"\nKHÔNG kết luận — không trích được test mẫu: {len(no_sample)} bài")
        print(f"  {', '.join(r['id'] for r in sorted(no_sample, key=lambda r: r['id']))}")

    print("\n" + "-" * 68)
    print(f"Tổng: {len(ok)} ok | {len(broken)} lỗi oracle | "
          f"{len(suspect_multi)} nhiều-đáp-án | {len(no_sample)} thiếu-sample")

    if args.json:
        payload = {
            "broken_ids": sorted(r["id"] for r in broken),
            "broken": sorted(broken, key=lambda r: r["id"]),
            "counts": {"ok": len(ok), "broken": len(broken),
                       "multiple_valid_answers": len(suspect_multi),
                       "no_sample": len(no_sample)},
        }
        save_json(payload, Path(args.json))
        print(f"\nĐã ghi danh sách bài lỗi ra: {args.json}")


if __name__ == "__main__":
    main()
