"""
Chốt oracle + pool đánh giá S+/S− cho từng bài — bước 2/4 (xem docs/evaluation.md).

Với mỗi bài trong eval/problems.json:
  * ORACLE cho pha sinh test = một S+ C++ (thứ tự theo seed) tái lập ĐÚNG mọi test
    mẫu của đề trên máy chấm cục bộ. Oracle chỉ dùng lúc SINH test của ta; nó bị
    loại khỏi pool đánh giá, và đáp án cuối cùng vẫn do đa số S+ quyết định.
  * POOL ĐÁNH GIÁ = k_pos S+ + k_neg S− lấy phân tầng theo ngôn ngữ, tất định.
    Pool được GHI RA ĐĨA và dùng NGUYÊN VẸN cho mọi phương pháp (ours / CC+ /
    HardTests) — điều kiện để so sánh cặp có nghĩa.

Pha sinh test KHÔNG bao giờ được thấy pool này (tránh đúng lỗi rò rỉ của
CodeContests-O: tối ưu bộ test trên chính tập lời giải dùng để đánh giá).

Cách chạy (cần container tcgen-judge):
    python build_pools.py                       # mọi bài, có resume
    python build_pools.py --ids 1000_A,1003_B
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipelines.benchmark import outputs_equal
from pipelines.dataset import Problem, load_problems_by_id
from pipelines.execution import run_batch
from pipelines.samples import parse_samples
from run_benchmark import sample_submissions

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def limits(problem: Problem, tl_factor: float) -> tuple[float, int]:
    """(giới hạn CPU giây, bộ nhớ KB) dùng CHUNG cho chọn oracle và đánh giá."""
    return (max(1.0, problem.time_limit_ms / 1000.0 * tl_factor),
            max(65536, problem.memory_limit_mb * 1024))


def passes_samples(sub, problem: Problem, samples, tl_factor: float) -> bool:
    tl, mem = limits(problem, tl_factor)
    res = run_batch(sub.judge_code, sub.language_id, [i for i, _ in samples],
                    cpu_time_limit=tl, memory_limit_kb=mem)
    # Lỗi máy chấm (container quá tải / docker exec hỏng) không phải phán quyết về
    # lời giải: ném ra để bài KHÔNG bị ghi "no_oracle" — lần chạy sau thử lại.
    if any(str(r.get("status", "")).startswith(("System Error", "Internal Error")) for r in res):
        raise RuntimeError(f"máy chấm lỗi: {res[0].get('stderr', '')[:120]}")
    return all(r.get("ok") and outputs_equal(o, r.get("stdout", ""), problem.checker_kind,
                                             problem.checker_eps)
               for r, (_, o) in zip(res, samples))


def build_pool(meta: dict, problem: Problem, args) -> dict:
    samples = parse_samples(problem.description)
    rng = random.Random(f"{args.seed}:{problem.id}")
    cands = [s for s in problem.correct if s.language.lower() in ("cpp", "c++")]
    rng.shuffle(cands)

    oracle, tried = None, []
    for s in cands[:args.max_oracle_tries]:
        tried.append(s.label)
        # Trượt phải lặp lại mới tính: TLE giả do máy đang tải nặng đã loại oan
        # oracle của 117_A, 1178_B ở lượt đầu.
        if (passes_samples(s, problem, samples, args.tl_factor)
                or passes_samples(s, problem, samples, args.tl_factor)):
            oracle = s
            break
    if oracle is None:
        return {"id": problem.id, "status": "no_oracle", "tried": tried}

    rest = [s for s in problem.correct if s.label != oracle.label]
    pos = sample_submissions(rest, args.k_pos, args.seed)
    neg = sample_submissions(problem.incorrect, args.k_neg, args.seed)
    tl, mem = limits(problem, args.tl_factor)
    return {
        "id": problem.id, "status": "ok",
        "difficulty": meta.get("difficulty"), "era": meta.get("era"),
        "checker_kind": problem.checker_kind, "checker_eps": problem.checker_eps,
        "time_limit_s": tl, "memory_limit_kb": mem, "tl_factor": args.tl_factor,
        "oracle": {"label": oracle.label, "language": oracle.language},
        "positives": [s.label for s in pos],
        "negatives": [s.label for s in neg],
        "available": {"correct": len(problem.correct), "incorrect": len(problem.incorrect)},
        "samples": [list(p) for p in samples],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Chọn oracle + pool S+/S− cố định")
    ap.add_argument("--problems", default=str(EVAL / "problems.json"))
    ap.add_argument("--dataset", default=str(ROOT))
    ap.add_argument("--ids", default="")
    ap.add_argument("--k-pos", type=int, default=12,
                    help="số S+ mỗi bài (dư so với 10 để bù phần rớt cổng test mẫu)")
    ap.add_argument("--k-neg", type=int, default=20)
    ap.add_argument("--tl-factor", type=float, default=2.0,
                    help="nhân giới hạn thời gian của đề (máy cục bộ chậm hơn máy chấm gốc)")
    ap.add_argument("--max-oracle-tries", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    from local_judge import container_ready
    ok, msg = container_ready()
    if not ok:
        sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")

    metas = {m["id"]: m for m in json.loads(Path(args.problems).read_text(encoding="utf-8"))["problems"]}
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] or sorted(metas)
    pool_dir = EVAL / "pools"
    pool_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (pool_dir / f"{i}.json").exists()]
    print(f"{len(ids)} bài, {len(ids) - len(todo)} đã có pool, chạy {len(todo)}")

    # Nạp dataset MỘT lần trước khi chia luồng: load_from_disk đồng thời từ nhiều
    # luồng làm tqdm vỡ (AttributeError: _lock) và mất bài.
    load_problems_by_id(args.dataset, [])

    def _one(pid: str) -> dict:
        (problem,), _ = load_problems_by_id(args.dataset, [pid])
        try:
            rec = build_pool(metas.get(pid, {}), problem, args)
        except Exception as e:
            rec = {"id": pid, "status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        # Lỗi máy chấm (container chết giữa chừng) KHÔNG được ghi lại — lần sau thử tiếp.
        if rec["status"] != "error":
            (pool_dir / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
        return rec

    stats: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, rec in enumerate(ex.map(_one, todo), 1):
            stats[rec["status"]] = stats.get(rec["status"], 0) + 1
            print(f"\r  {n}/{len(todo)} {stats}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    pools = [json.loads((pool_dir / f"{i}.json").read_text(encoding="utf-8"))
             for i in ids if (pool_dir / f"{i}.json").exists()]
    manifest = {"config": vars(args),
                "problems": [{"id": p["id"], "oracle": p["oracle"]["label"],
                              "difficulty": p.get("difficulty"), "era": p.get("era")}
                             for p in pools if p["status"] == "ok"],
                "no_oracle": [p["id"] for p in pools if p["status"] != "ok"]}
    (EVAL / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"manifest: {len(manifest['problems'])} bài dùng được, "
          f"{len(manifest['no_oracle'])} không tìm được oracle → {EVAL / 'manifest.json'}")


if __name__ == "__main__":
    main()
