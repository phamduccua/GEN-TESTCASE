"""
Dựng các bộ test baseline dưới eval/suites/ — bước 3/4 (xem docs/evaluation.md).

  samples/<ID>/  test mẫu trong đề (tách tất định, pipelines/samples.py)
  ccplus_regen/  CC+ SINH LẠI TẠI MÁY từ generator + generator_cmd + validator có
                 sẵn trong dataset (bộ "1x"). CHỈ để đối chiếu với bộ công bố —
                 bảng chính dùng ccplus_5x/ccplus_1x/hardtests ĐÃ CÔNG BỐ, do
                 fetch_baselines.py tải về.
  ours           không nằm ở đây — là eval/ours do run_benchmark --manifest sinh.

Mọi bộ chỉ giữ INPUT; đáp án do đa số S+ quyết định ở run_consensus_eval.py.

Cách chạy (cần container tcgen-judge, đã mount eval/):
    python prepare_suites.py
    python prepare_suites.py --ids 1000_A --suites ccplus_regen
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipelines.dataset import _id_index, load_dataset_row
from pipelines.execution import run_testlib
from pipelines.suites import write_suite

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def gen_commands(generator_cmd: str) -> list[list[str]]:
    """Dòng `./gen -n 5 -type x` → ["-n", "5", "-type", "x"]. Bỏ chú thích và dòng lạ."""
    out = []
    for line in (generator_cmd or "").splitlines():
        line = line.strip()
        if not line.startswith("./gen"):
            continue
        try:
            args = shlex.split(line)[1:]
        except ValueError:
            continue
        if any(a in (">", "<", "|", ";") for a in args):
            continue
        out.append(args)
    return out


def build_ccplus(pid: str, dataset: str) -> dict:
    row = load_dataset_row(dataset, pid)
    cmds = gen_commands(row.get("generator_cmd") or "")
    if not row.get("generator") or not cmds:
        return {"id": pid, "status": "no_generator"}
    gen = run_testlib(row["generator"], args_list=cmds, cpu_time_limit=30.0)
    if not gen["compile_ok"]:
        return {"id": pid, "status": "generator_compile_error",
                "detail": gen["compile_output"][:300]}
    produced = [r["stdout"] for r in gen["results"] if r.get("ok") and r.get("stdout", "").strip()]
    gen_failed = len(cmds) - len(produced)

    invalid = 0
    if row.get("validator") and produced:
        val = run_testlib(row["validator"], stdins=produced)
        if val["compile_ok"]:
            keep = [r.get("ok") for r in val["results"]]
            invalid = keep.count(False)
            produced = [x for x, k in zip(produced, keep) if k]
    inputs = list(dict.fromkeys(produced))           # bỏ trùng, giữ thứ tự
    write_suite(EVAL / "suites" / "ccplus_regen", pid, inputs,
                {"source": "Code-Contests-Plus generator (1x, regenerated locally)",
                 "commands": len(cmds), "generator_failed": gen_failed,
                 "validator_rejected": invalid, "duplicates": len(produced) - len(inputs)})
    return {"id": pid, "status": "ok", "n_tests": len(inputs),
            "generator_failed": gen_failed, "validator_rejected": invalid}


def build_samples(pid: str) -> dict:
    pool = json.loads((EVAL / "pools" / f"{pid}.json").read_text(encoding="utf-8"))
    inputs = [i for i, _ in pool.get("samples", [])]
    write_suite(EVAL / "suites" / "samples", pid, inputs, {"source": "problem statement"})
    return {"id": pid, "status": "ok", "n_tests": len(inputs)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Dựng bộ test mẫu (+ CC+ sinh lại để đối chiếu)")
    ap.add_argument("--manifest", default=str(EVAL / "manifest.json"))
    ap.add_argument("--dataset", default=str(ROOT))
    ap.add_argument("--ids", default="")
    ap.add_argument("--suites", default="samples", help="samples và/hoặc ccplus_regen")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="dựng lại cả bài đã có")
    args = ap.parse_args()

    from local_judge import container_ready, to_container_path
    ok, msg = container_ready()
    if not ok:
        sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")
    if to_container_path(str(EVAL / "x")) is None:
        sys.exit("eval/ chưa nằm trong MOUNTS của local_judge.py")

    ids = ([x.strip() for x in args.ids.split(",") if x.strip()] or
           [p["id"] for p in json.loads(Path(args.manifest).read_text(encoding="utf-8"))["problems"]])
    _id_index(str(args.dataset))          # nạp dataset MỘT lần trước khi chia luồng
    report = {}
    for suite in [s.strip() for s in args.suites.split(",") if s.strip()]:
        todo = [i for i in ids if args.force or not (EVAL / "suites" / suite / i / "_source.json").exists()]
        print(f"[{suite}] {len(ids) - len(todo)} đã có, dựng {len(todo)}")
        fn = (lambda i: build_samples(i)) if suite == "samples" else (lambda i: build_ccplus(i, args.dataset))
        stats: dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for n, rec in enumerate(ex.map(fn, todo), 1):
                report.setdefault(suite, {})[rec["id"]] = rec
                stats[rec["status"]] = stats.get(rec["status"], 0) + 1
                print(f"\r  {n}/{len(todo)} {stats}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
    (EVAL / "raw").mkdir(parents=True, exist_ok=True)
    (EVAL / "raw" / "prepare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
