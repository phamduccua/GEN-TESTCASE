"""
Chọn tập bài đánh giá từ Code-Contests-Plus (arrow cục bộ) — phân tầng, tất định.

Bước 1/4 của giao thức đánh giá đồng thuận (xem docs/evaluation.md):

    select_problems.py → build_pools.py → prepare_suites.py → run_consensus_eval.py

Lọc (theo tinh thần Appendix A.1 của CodeContests-O):
  * checker là special judge (đọc `inf`) → loại: nhiều đáp án hợp lệ, đồng thuận
    theo so khớp output không áp dụng được;
  * bài interactive, đề có `<image>` (đề thiếu thông tin) → loại;
  * không tách được test mẫu → loại (cần cho cổng tái lập môi trường);
  * quá ít S+ / S− để vừa chọn oracle vừa lấy đủ pool.

Phân tầng: độ khó (chữ cái A..E, F+) × thời kỳ (tam phân vị contest id), phân bổ
tỉ lệ thuận, lấy mẫu trong mỗi tầng theo seed.

Cách chạy (không cần Docker, không gọi LLM):
    python select_problems.py --n 1000
    python select_problems.py --n 50 --out eval/problems_pilot.json   # chạy thử
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from pipelines.dataset import classify_checker_regex
from pipelines.samples import parse_samples

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

_INTERACTIVE = re.compile(r"^\s*Interaction\s*$|\binteractive problem\b", re.M | re.I)


def _read_shard(path: str) -> pa.Table:
    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(src).read_all()


def build_index(dataset_dir: Path) -> list[dict]:
    """Một dòng/bài với đủ thông tin để lọc — đọc thẳng arrow, không nạp mã nguồn."""
    rows = []
    shards = sorted(glob.glob(str(dataset_dir / "data-*.arrow")))
    if not shards:
        raise FileNotFoundError(f"không thấy data-*.arrow trong {dataset_dir}")
    for i, path in enumerate(shards, 1):
        t = _read_shard(path)
        cols = {c: t.column(c).to_pylist() for c in
                ("id", "source", "description", "time_limit", "memory_limit", "checker")}
        nc = pc.list_value_length(t.column("correct_submissions")).to_pylist()
        ni = pc.list_value_length(t.column("incorrect_submissions")).to_pylist()
        for k, pid in enumerate(cols["id"]):
            desc = cols["description"][k] or ""
            kind, eps = classify_checker_regex(cols["checker"][k] or "")
            m = re.match(r"(\d+)_([A-Z])", pid or "")
            rows.append({
                "id": pid, "source": cols["source"][k],
                "contest": int(m.group(1)) if m else None,
                "letter": m.group(2) if m else None,
                "checker_kind": kind, "checker_eps": eps,
                "time_limit": cols["time_limit"][k], "memory_limit": cols["memory_limit"][k],
                "n_correct": nc[k] or 0, "n_incorrect": ni[k] or 0,
                "n_samples": len(parse_samples(desc)),
                "interactive": bool(_INTERACTIVE.search(desc)),
                "has_image": "<image>" in desc,
            })
        print(f"\r  đọc shard {i}/{len(shards)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return rows


def difficulty(letter: str) -> str:
    return letter if letter in "ABCDE" else "F+"


def eligible(r: dict, min_correct: int, min_incorrect: int) -> str | None:
    """Lý do loại (None = giữ)."""
    if r["source"] != "Codeforces" or r["contest"] is None:
        return "not_codeforces"
    if r["checker_kind"] == "special":
        return "special_judge"
    if r["interactive"]:
        return "interactive"
    if r["has_image"]:
        return "image_in_statement"
    if not r["n_samples"]:
        return "no_parsable_sample"
    if r["n_correct"] < min_correct:
        return "few_correct"
    if r["n_incorrect"] < min_incorrect:
        return "few_incorrect"
    return None


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Phân bổ tỉ lệ thuận theo tầng (độ khó × thời kỳ), làm tròn theo phần dư lớn nhất."""
    contests = sorted(r["contest"] for r in rows)
    cut1, cut2 = contests[len(contests) // 3], contests[2 * len(contests) // 3]
    for r in rows:
        r["difficulty"] = difficulty(r["letter"])
        r["era"] = "early" if r["contest"] < cut1 else ("mid" if r["contest"] < cut2 else "late")
    strata: dict[tuple, list[dict]] = {}
    for r in rows:
        strata.setdefault((r["difficulty"], r["era"]), []).append(r)
    n = min(n, len(rows))
    quota = {k: n * len(v) / len(rows) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - alloc[k], reverse=True)[:n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(seed)
    picked = []
    for k in sorted(strata):
        group = sorted(strata[k], key=lambda r: r["id"])
        rng.shuffle(group)
        picked += group[:alloc[k]]
    return sorted(picked, key=lambda r: r["id"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Chọn tập bài đánh giá phân tầng")
    ap.add_argument("--dataset", default=str(ROOT))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    # Cần (oracle + k_pos S+) và k_neg S−; dư một chút để còn chỗ sau cổng test mẫu.
    ap.add_argument("--min-correct", type=int, default=15)
    ap.add_argument("--min-incorrect", type=int, default=10)
    ap.add_argument("--exclude-ids", default="",
                    help="file JSON/văn bản chứa thêm id cần loại")
    ap.add_argument("--keep-dev", action="store_true",
                    help="KHÔNG loại các bài đã dùng lúc phát triển pipeline (config/dev_ids.json)")
    ap.add_argument("--out", default=str(EVAL / "problems.json"))
    args = ap.parse_args()

    EVAL.mkdir(exist_ok=True)
    index_path = EVAL / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index = build_index(Path(args.dataset))
        index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

    # Bài đã dùng để chỉnh prompt / taxonomy là tập PHÁT TRIỂN: đưa vào tập đánh giá
    # là rò rỉ (prompt đã được sửa cho tới khi chúng chạy tốt).
    excluded_ids: set[str] = set()
    if not args.keep_dev:
        dev = ROOT / "config" / "dev_ids.json"
        excluded_ids = set(json.loads(dev.read_text(encoding="utf-8"))["ids"]) if dev.exists() else set()
        print(f"Loại {len(excluded_ids)} bài tập phát triển ({dev.name}): {sorted(excluded_ids)[:10]}...")
    if args.exclude_ids:
        excluded_ids |= set(re.findall(r"\d+_[A-Z]\d?", Path(args.exclude_ids).read_text(encoding="utf-8")))

    reasons = Counter()
    pool = []
    for r in index:
        why = "dev_set" if r["id"] in excluded_ids else eligible(r, args.min_correct, args.min_incorrect)
        reasons[why or "kept"] += 1
        if not why:
            pool.append(r)
    picked = stratified_sample(pool, args.n, args.seed)

    out = {
        "config": vars(args),
        "filter_counts": dict(reasons),
        "strata": dict(Counter(f"{r['difficulty']}/{r['era']}" for r in picked)),
        "problems": picked,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tổng {len(index)} bài | lọc: {dict(reasons)}")
    print(f"Chọn {len(picked)} bài → {args.out}")
    print(f"  theo độ khó: {dict(sorted(Counter(r['difficulty'] for r in picked).items()))}")
    print(f"  theo thời kỳ: {dict(Counter(r['era'] for r in picked))}")
    print(f"  checker: {dict(Counter(r['checker_kind'] for r in picked))}")


if __name__ == "__main__":
    main()
