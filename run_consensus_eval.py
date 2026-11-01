"""
Đánh giá TPR/TNR theo đồng thuận S+ — bước 4/4 (xem docs/evaluation.md).

Với mỗi bài trong eval/manifest.json và mỗi bộ test (ours, ccplus_5x, ...):
  1. Chạy MỌI bài nộp của pool cố định (eval/pools/<ID>.json) trên MỌI test, không
     dừng sớm (ma trận đầy đủ — cần cho phân tích theo chủ đề taxonomy).
     Kết quả thô lưu eval/runs/<ID>/<bộ>.jsonl → chạy lại/thêm bộ mới không phải
     chấm lại phần đã có.
  2. Bài nộp không biên dịch/chạy được trong môi trường của ta → loại khỏi pool
     (như CodeContests-O). S+ trượt test mẫu của đề → loại (không tái lập được).
  3. Đáp án mỗi test = đa số S+; test không có đa số → không hợp lệ, bị bỏ.
  4. Lọc S+ lệch đa số trên bộ THAM CHIẾU, ba chế độ (báo cáo cả ba):
       loo     test mẫu + mọi bộ thuộc HỌ PHƯƠNG PHÁP KHÁC (họ = tên trước "_":
               ccplus_5x/ccplus_1x cùng họ "ccplus", ours/ours_notax cùng họ "ours").
               Không bộ nào được lọc bằng chính nó hay biến thể của nó.  ← CHÍNH
       samples chỉ cổng test mẫu (đối xứng tuyệt đối, bảo thủ)
       none    không lọc gì, kể cả cổng test mẫu
  5. TPR, TNR, TNR_hard (trên S− đã qua test mẫu), tỉ lệ test không hợp lệ;
     macro theo bài + CI bootstrap; so sánh cặp ours vs từng baseline.

Cách chạy (cần container tcgen-judge đã mount eval/):
    python run_consensus_eval.py
    python run_consensus_eval.py --ids 1000_A --suites ours=eval/ours,ccplus_5x=eval/suites/ccplus_5x
    python run_consensus_eval.py --report-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pipelines.benchmark import UNMEASURABLE
from pipelines.consensus import (
    PASS, RunResult, SuiteMatrix, aggregate, build_matrix, clean_positives,
    paired_bootstrap, suite_metrics,
)
from pipelines.dataset import load_problems_by_id
from pipelines.execution import run_batch
from pipelines.suites import SuiteTest, scan_suite

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"
DEFAULT_SUITES = ("ours=eval/ours,ccplus_5x=eval/suites/ccplus_5x,"
                  "ccplus_1x=eval/suites/ccplus_1x,hardtests=eval/suites/hardtests")
SAMPLES = "samples"
MODES = ("loo", "samples", "none")
METRICS = ("TPR", "TNR", "TNR_hard", "invalid_test_rate")
FLOAT_STDOUT_CAP = 1_000_000          # bài so số thực cần stdout thật để so theo eps

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def attempted(problem_dir: Path) -> bool:
    """Phương pháp đã xử lý bài này (có dấu sinh / dấu tải) dù không ra test."""
    return (problem_dir / "_generation.json").exists() or (problem_dir / "_source.json").exists()


def family(suite: str) -> str:
    return suite.split("_")[0]


def parse_suites(spec: str) -> dict[str, Path]:
    out = {}
    for part in spec.split(","):
        name, _, path = part.partition("=")
        if name.strip() and path.strip():
            out[name.strip()] = (ROOT / path.strip()).resolve()
    if SAMPLES in out:
        raise ValueError("bộ 'samples' luôn được thêm tự động từ eval/suites/samples")
    return out


# --------------------------------------------------------------------------- #
# Chạy + lưu đệm
# --------------------------------------------------------------------------- #

def tests_signature(tests: list[SuiteTest]) -> str:
    h = hashlib.sha256()
    for t in tests:
        h.update(f"{t.name}:{os.path.getsize(t.input_path)}\n".encode())
    return h.hexdigest()[:16]


def run_submission(sub, tests: list[SuiteTest], pool: dict, chunk: int) -> dict:
    """Một bài nộp trên mọi test của một bộ. Trả {results: [...]} hoặc {error}."""
    tl, mem = pool["time_limit_s"], pool["memory_limit_kb"]
    cap = FLOAT_STDOUT_CAP if pool["checker_kind"] == "float" else 0
    wall = max(5.0, tl * 2)
    results: list[list] = []
    for start in range(0, len(tests), chunk):
        part = tests[start:start + chunk]
        res = run_batch(sub.judge_code, sub.language_id, [], cpu_time_limit=tl,
                        memory_limit_kb=mem, stdin_paths=[t.input_path for t in part],
                        timeout=int(len(part) * wall + 180), digest=True,
                        stdout_return_cap=cap)
        for r in res:
            status = r.get("status", "")
            if any(status.startswith(s) for s in UNMEASURABLE):
                return {"error": f"{status}: {(r.get('stderr') or '')[:200]}"}
            out = r.get("stdout") if cap and not r.get("stdout_truncated") else None
            results.append(RunResult(status, bool(r.get("ok")), r.get("digest", ""), out).to_json())
    return {"results": results}


def load_runs(path: Path, sig: str) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:      # dòng cụt do bị dừng giữa lúc ghi
                    continue
                if r.get("sig") == sig:
                    done[r["label"]] = r
    return done


def run_suite(pid: str, suite: str, tests: list[SuiteTest], subs: list, pool: dict,
              args) -> dict[str, dict]:
    path = EVAL / "runs" / pid / f"{suite}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    sig = tests_signature(tests)
    done = load_runs(path, sig)
    todo = [s for s in subs if s.label not in done]
    if not todo:
        return done
    lock = threading.Lock()
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_submission, s, tests, pool, args.chunk): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"error": f"System Error: {type(e).__name__}: {e}"[:300]}
            if r.get("error", "").startswith(("System Error", "Internal Error")):
                continue                    # lỗi máy chấm — không ghi, lần sau chạy lại
            rec = {"label": s.label, "sig": sig, **r}
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            done[s.label] = rec
    return done


# --------------------------------------------------------------------------- #
# Một bài
# --------------------------------------------------------------------------- #

def evaluate_problem(pid: str, suites: dict[str, Path], args) -> dict | None:
    pool = json.loads((EVAL / "pools" / f"{pid}.json").read_text(encoding="utf-8"))
    (problem,), _ = load_problems_by_id(args.dataset, [pid], {pid: pool["oracle"]["label"]})
    by_label = {s.label: s for s in problem.correct + problem.incorrect}
    subs = [by_label[l] for l in pool["positives"] + pool["negatives"] if l in by_label]
    kind, eps = pool["checker_kind"], pool["checker_eps"]

    sample_tests = scan_suite(EVAL / "suites" / SAMPLES / pid)
    if not sample_tests:
        print(f"[{pid}] thiếu eval/suites/samples — chạy prepare_suites.py trước")
        return None
    available = {SAMPLES: sample_tests}
    empty: set[str] = set()
    for name, root in suites.items():
        tests = scan_suite(root / pid, args.max_per_family if family(name) == "ours" else 0)
        if tests:
            available[name] = tests
        elif attempted(root / pid):
            # Phương pháp đã chạy cho bài này nhưng không ra test nào (sinh hỏng, hoặc
            # dataset baseline để rỗng) → bộ RỖNG: TPR = 1, TNR = 0. Bỏ bài đi thay vì
            # tính như vậy là âm thầm loại đúng những bài khó nhất của phương pháp.
            available[name] = []
            empty.add(name)

    runs: dict[str, dict[str, dict]] = {}
    for name, tests in available.items():
        runs[name] = run_suite(pid, name, tests, subs, pool, args)

    # Bài nộp lỗi biên dịch / môi trường ở BẤT KỲ bộ nào → loại khỏi pool chung.
    broken = {l: r["error"] for rs in runs.values() for l, r in rs.items() if r.get("error")}
    complete = {l for l in by_label if all(l in runs[n] for n in available)}
    pos_all = [l for l in pool["positives"] if l in complete and l not in broken]
    neg = [l for l in pool["negatives"] if l in complete and l not in broken]

    def rr(name: str) -> dict[str, list[RunResult]]:
        return {l: [RunResult.from_json(x) for x in runs[name][l]["results"]]
                for l in pos_all + neg}

    samples_m = build_matrix(SAMPLES, [t.name for t in sample_tests], rr(SAMPLES), set(),
                             kind, eps, answers=[o for _, o in pool["samples"]])
    gated = [l for l in pos_all if samples_m.passes_all(l)]
    neg_past = [l for l in neg if samples_m.passes_all(l)]
    mats: dict[str, SuiteMatrix] = {
        n: build_matrix(n, [t.name for t in available[n]], rr(n), set(gated), kind, eps,
                        args.min_support)
        for n in available if n != SAMPLES}

    out = {"id": pid, "difficulty": pool.get("difficulty"), "era": pool.get("era"),
           "pool": {"positives": len(pool["positives"]), "negatives": len(pool["negatives"]),
                    "broken": broken, "sample_gate_removed": sorted(set(pos_all) - set(gated))},
           "suites": {}}
    for name, m in mats.items():
        entry = {"modes": {}}
        for mode in MODES:
            if mode == "none":
                kept, removed = pos_all, {}       # không cả cổng test mẫu
            else:
                ref = [x for n, x in mats.items()
                       if mode == "loo" and family(n) != family(name) and x.tests]
                kept, removed = clean_positives(gated, ref)
            entry["modes"][mode] = {**suite_metrics(m, kept, neg, neg_past),
                                    "removed_positives": removed}
        entry["tests"] = [{"name": t.name, **t.meta,
                           "consensus": c.status, "support": c.support, "n_ok": c.n_ok}
                          for t, c in zip(available[name], m.consensus)]
        entry["rows"] = {l: m.rows[l] for l in gated + neg}
        entry["negatives"] = neg
        entry["empty"] = name in empty
        out["suites"][name] = entry
    (EVAL / "runs" / pid / "result.json").write_text(json.dumps(out, ensure_ascii=False),
                                                     encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# Báo cáo
# --------------------------------------------------------------------------- #

def theme_attribution(results: list[dict], suite: str) -> dict:
    """
    Theo chủ đề taxonomy của bộ `suite`: bao nhiêu S− bị chủ đề bắt, và bao nhiêu
    CHỈ chủ đề đó bắt (bỏ chủ đề là mất) — tổng trên mọi bài.
    """
    agg: dict[str, dict] = {}
    for r in results:
        e = r["suites"].get(suite)
        if not e:
            continue
        tests = e["tests"]
        themes = sorted({t.get("theme") or "?" for t in tests})
        for label in e["negatives"]:
            row = e["rows"].get(label, "")
            hit = {tests[j].get("theme") or "?" for j, c in enumerate(row)
                   if c not in (PASS, "-")}
            for th in themes:
                a = agg.setdefault(th, {"problems": set(), "kills": 0, "exclusive": 0})
                a["problems"].add(r["id"])
            for th in hit:
                agg[th]["kills"] += 1
                agg[th]["exclusive"] += hit == {th}
    return {k: {"problems": len(v["problems"]), "kills": v["kills"], "exclusive_kills": v["exclusive"]}
            for k, v in sorted(agg.items(), key=lambda kv: -kv[1]["exclusive"])}


def write_report(results: list[dict], suites: list[str], primary: str) -> None:
    report: dict = {"n_problems": len(results), "primary": primary, "modes": {}}
    for mode in MODES:
        per_suite = {}
        for s in suites:
            pp = {r["id"]: r["suites"][s]["modes"][mode] for r in results if s in r["suites"]}
            per_suite[s] = {m: aggregate(pp, m) for m in METRICS}
            per_suite[s]["coverage"] = sum(1 for r in results
                                           if s in r["suites"] and not r["suites"][s].get("empty"))
            per_suite[s]["micro"] = {
                "TPR": (sum(x["TP"] for x in pp.values()) / max(1, sum(x["n_pos"] for x in pp.values()))),
                "TNR": (sum(x["TN"] for x in pp.values()) / max(1, sum(x["n_neg"] for x in pp.values()))),
            }
        paired = {}
        if primary in suites:
            for s in suites:
                if s == primary:
                    continue
                # So cặp trên các bài mà CẢ HAI bộ đều có test (bảng chính tính bộ rỗng).
                both = [r for r in results if primary in r["suites"] and s in r["suites"]
                        and not r["suites"][primary].get("empty") and not r["suites"][s].get("empty")]
                paired[s] = {}
                for m in ("TPR", "TNR", "TNR_hard"):
                    rows = [(r["suites"][primary]["modes"][mode][m], r["suites"][s]["modes"][mode][m])
                            for r in both]
                    rows = [(a, b) for a, b in rows if a is not None and b is not None]
                    paired[s][m] = paired_bootstrap([a for a, _ in rows], [b for _, b in rows])
        by_diff = {}
        for s in suites:
            groups: dict[str, list[dict]] = {}
            for r in results:
                if s in r["suites"]:
                    groups.setdefault(r.get("difficulty") or "?", []).append(r["suites"][s]["modes"][mode])
            by_diff[s] = {d: {m: aggregate({str(i): x for i, x in enumerate(g)}, m)["macro"]
                              for m in ("TPR", "TNR")} for d, g in sorted(groups.items())}
        report["modes"][mode] = {"suites": per_suite, "paired_vs_" + primary: paired,
                                 "by_difficulty": by_diff}
    if primary in suites:
        report["theme_attribution"] = theme_attribution(results, primary)
    (EVAL / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    def pct(x):
        return "-" if x is None else f"{x * 100:.2f}"

    L = ["# Đánh giá đồng thuận S+", "",
         f"{len(results)} bài. Lớp dương = lời giải ĐÚNG (quy ước CodeContests+/-O). "
         "Macro = trung bình theo bài, CI 95% bootstrap theo bài. Bài mà một phương pháp "
         "không ra test nào (sinh hỏng / baseline rỗng) được tính là bộ RỖNG (TPR=1, TNR=0) "
         "— cột `có test` là số bài thực sự có test.", ""]
    for mode in MODES:
        L += [f"## Lọc S+: `{mode}`" + ("  (chính)" if mode == "loo" else ""), "",
              "| bộ test | bài | có test | TPR | CI | TNR | CI | TNR_hard | test không hợp lệ | TPR micro | TNR micro |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, e in report["modes"][mode]["suites"].items():
            ci = lambda m: "-" if not e[m]["ci95"] else f"[{pct(e[m]['ci95'][0])}, {pct(e[m]['ci95'][1])}]"
            L.append(f"| {s} | {e['TPR']['n_problems']} | {e['coverage']} | {pct(e['TPR']['macro'])} | {ci('TPR')} | "
                     f"{pct(e['TNR']['macro'])} | {ci('TNR')} | {pct(e['TNR_hard']['macro'])} | "
                     f"{pct(e['invalid_test_rate']['macro'])} | {pct(e['micro']['TPR'])} | "
                     f"{pct(e['micro']['TNR'])} |")
        pv = report["modes"][mode].get("paired_vs_" + primary) or {}
        if pv:
            L += ["", f"So cặp `{primary}` − baseline (trên các bài cả hai bộ đều có test):", "",
                  "| baseline | chỉ số | n | hiệu TB | CI 95% | p |", "|---|---|---|---|---|---|"]
            for s, ms in pv.items():
                for m, d in ms.items():
                    if d.get("n"):
                        L.append(f"| {s} | {m} | {d['n']} | {d['mean_diff'] * 100:+.2f} | "
                                 f"[{d['ci95'][0] * 100:+.2f}, {d['ci95'][1] * 100:+.2f}] | "
                                 f"{d['p_two_sided']:.4f} |")
        L.append("")
    if ta := report.get("theme_attribution"):
        L += [f"## Đóng góp theo chủ đề taxonomy (`{primary}`)", "",
              "| chủ đề | bài | S− bị bắt | chỉ chủ đề này bắt |", "|---|---|---|---|"]
        L += [f"| {k} | {v['problems']} | {v['kills']} | {v['exclusive_kills']} |" for k, v in ta.items()]
    (EVAL / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Đã ghi {EVAL / 'report.md'} và report.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá TPR/TNR theo đồng thuận S+")
    ap.add_argument("--manifest", default=str(EVAL / "manifest.json"))
    ap.add_argument("--dataset", default=str(ROOT))
    ap.add_argument("--suites", default=DEFAULT_SUITES, help="tên=thư mục,... (thư mục phải được mount)")
    ap.add_argument("--primary", default="ours", help="bộ test đem so cặp với các bộ còn lại")
    ap.add_argument("--ids", default="")
    ap.add_argument("--max-per-family", type=int, default=0,
                    help="số tệp mỗi family của bộ ours (0 = tất cả)")
    ap.add_argument("--min-support", type=int, default=2, help="số phiếu S+ tối thiểu cho đáp án")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=50, help="số test mỗi lần docker exec")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    suites = parse_suites(args.suites)
    ids = ([x.strip() for x in args.ids.split(",") if x.strip()] or
           [p["id"] for p in json.loads(Path(args.manifest).read_text(encoding="utf-8"))["problems"]])

    if not args.report_only:
        from local_judge import container_ready, to_container_path
        ok, msg = container_ready()
        if not ok:
            sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")
        for name, root in {**suites, SAMPLES: EVAL / "suites" / SAMPLES}.items():
            if to_container_path(str(root / "x")) is None:
                sys.exit(f"bộ {name}: {root} nằm ngoài MOUNTS của local_judge.py — container không đọc được")
        t0 = time.time()
        for n, pid in enumerate(ids, 1):
            try:
                r = evaluate_problem(pid, suites, args)
            except Exception as e:
                print(f"[{pid}] LỖI {type(e).__name__}: {e}")
                continue
            if r:
                brief = "  ".join(
                    f"{s}: TPR={pct_or(e['modes']['loo']['TPR'])} TNR={pct_or(e['modes']['loo']['TNR'])}"
                    for s, e in r["suites"].items())
                print(f"[{n}/{len(ids)}] {pid}  {brief}  ({time.time() - t0:.0f}s)", flush=True)

    results = []
    for pid in ids:
        p = EVAL / "runs" / pid / "result.json"
        if p.exists():
            results.append(json.loads(p.read_text(encoding="utf-8")))
    present = [s for s in suites if any(s in r["suites"] for r in results)]
    if results:
        write_report(results, present, args.primary)


def pct_or(x) -> str:
    return "-" if x is None else f"{x:.2f}"


if __name__ == "__main__":
    main()
