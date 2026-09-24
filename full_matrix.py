"""
Ma trận ĐẦY ĐỦ test × bài nộp — chạy MỌI test cho MỌI bài nộp, không dừng sớm.

Vì sao cần: pha chấm chính (run_benchmark / judge_one) dừng ở test sai ĐẦU TIÊN,
nên verdicts.json chỉ cho biết "test nào bắt được bài này TRƯỚC", phụ thuộc thứ
tự alphabet của chủ đề (boundary/ luôn chạy trước và nhận hết công). Muốn biết
giá trị THẬT của từng test / family / taxonomy_key thì phải biết mọi test mà bài
nộp đó rớt.

Script này ĐỘC LẬP với pipeline sinh và chấm:
  * chỉ ĐỌC bench_out/<ID>/ (test đã sinh + verdicts.json để lấy đúng tập bài nộp
    đã chấm) — không ghi gì vào đó;
  * ghi mọi thứ ra bench_matrix/ (thư mục riêng).

Tập bài nộp: đúng các nhãn trong verdicts.json (bỏ các bài EXCLUDED vì lỗi biên
dịch/máy chấm). Tập test: dựng lại y hệt lượt chấm gốc bằng collect_tests với
files_per_family / max_tests đọc từ bench_out/results.json.

Tối ưu mặc định: bài nộp ĐÚNG đã Accepted ở lượt gốc thì đã chạy qua HẾT test
rồi — hàng của nó là toàn "A", suy ra được mà không chạy lại (--rejudge-accepted
để chạy lại thật).

Cách chạy (cần container tcgen-judge đang chạy):
    USE_LOCAL_JUDGE=1 python full_matrix.py                 # mọi bài, có resume
    USE_LOCAL_JUDGE=1 python full_matrix.py --ids 1017_E
    python full_matrix.py --analyze-only                    # chỉ phân tích lại

Đầu ra:
    bench_matrix/<ID>/rows.jsonl      một dòng / bài nộp: trạng thái trên từng test
    bench_matrix/<ID>/matrix.json     ma trận + metadata test
    bench_matrix/<ID>/analysis.json   phân tích theo test/family/chủ đề/key
    bench_matrix/report.json          tổng hợp mọi bài
    bench_matrix/report.md            báo cáo đọc được
    bench_matrix/by_taxonomy_key.csv, by_theme.csv, tests.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_LOCAL_JUDGE", "1")   # phải đặt TRƯỚC khi import pipelines

import argparse
import csv
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pipelines.benchmark import UNMEASURABLE, Testcase, outputs_equal
from pipelines.dataset import Submission, load_problems
from pipelines.execution import run_batch
from run_benchmark import DEFAULT_DATASET, DEFAULT_OUT, DEFAULT_XLSX, collect_tests

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).parent
DEFAULT_MATRIX = ROOT / "bench_matrix"

# Mã một ký tự cho từng ô của ma trận.
PASS, WA, TLE, RE, MLE, OTHER = "A", "W", "T", "R", "M", "X"


def _code(status: str, ok: bool, same: bool) -> str:
    if ok:
        return PASS if same else WA
    s = (status or "").lower()
    if "time" in s:
        return TLE
    if "memory" in s:
        return MLE
    if "runtime" in s or "nzec" in s or "signal" in s or "exit" in s:
        return RE
    return OTHER


# --------------------------------------------------------------------------- #
# Chạy
# --------------------------------------------------------------------------- #

def judge_full(sub: Submission, tests, problem, chunk: int) -> dict:
    """Chạy bài nộp trên TẤT CẢ test, trả {label, is_correct, cells, error}."""
    tl = max(1.0, problem.time_limit_ms / 1000.0 * 2.0)        # y hệt judge_submission
    mem_kb = max(65536, problem.memory_limit_mb * 1024)
    wall = max(5.0, tl * 2)
    cells: list[str] = []
    error = ""
    for start in range(0, len(tests), chunk):
        part = tests[start:start + chunk]
        results = run_batch(
            sub.judge_code, sub.language_id, [],
            cpu_time_limit=tl, memory_limit_kb=mem_kb,
            stdin_paths=[t.input_path for t in part],
            timeout=int(len(part) * wall + 180))
        for tc, res in zip(part, results):
            status = res.get("status", "")
            if any(status.startswith(s) for s in UNMEASURABLE):
                error = status + ": " + (res.get("stderr") or "")[:200]
                return {"label": sub.label, "is_correct": sub.is_correct,
                        "cells": "", "error": error}
            same = res.get("ok", False) and outputs_equal(tc.expected, res.get("stdout", ""))
            cells.append(_code(status, res.get("ok", False), same))
    return {"label": sub.label, "is_correct": sub.is_correct,
            "cells": "".join(cells), "error": error}


def collect_tests_lazy(test_dir: Path, max_tests: int, max_per_family: int) -> list[Testcase]:
    """
    Chọn ĐÚNG tập test như run_benchmark.collect_tests nhưng KHÔNG đọc nội dung input.

    collect_tests nạp mọi input vào RAM (1029_C: ~1 GB) dù máy chấm cục bộ chỉ cần
    đường dẫn — đó là thứ làm máy cạn bộ nhớ và tiến trình bị giết. Chỉ đáp án
    mong đợi được đọc (cần để so trên host, và nhỏ hơn nhiều).
    """
    if max_tests > 0:              # nhánh luân phiên hiếm dùng: giao lại hàm gốc
        return collect_tests(test_dir, max_tests, max_per_family=max_per_family)

    def _scale(family: Path) -> str:
        try:
            spec = json.loads((family / "_audit.json").read_text(encoding="utf-8"))
            return str((spec.get("family_spec") or {}).get("scale", ""))
        except (OSError, ValueError):
            return ""

    tests: list[Testcase] = []
    for cat_dir in sorted(p for p in test_dir.iterdir()
                          if p.is_dir() and p.name != "_constraints" and not p.name.startswith("_")):
        for family in sorted(cat_dir.iterdir()):
            if not family.is_dir():
                continue
            inputs = sorted(family.glob("input_*.txt"))
            if max_per_family > 0 and _scale(family) != "small":
                inputs = inputs[:max_per_family]
            for inp in inputs:
                out = family / inp.name.replace("input_", "output_")
                if not out.exists():
                    continue
                tests.append(Testcase(
                    name=f"{cat_dir.name}/{family.name}/{inp.name}", input="",
                    expected=out.read_text(encoding="utf-8", errors="replace"),
                    input_path=str(inp), expected_path=str(out)))
    return tests


def _load_config(out_root: Path) -> dict:
    p = out_root / "results.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("config", {})
    return {}


def _family_meta(test_dir: Path) -> dict[str, dict]:
    """'<chủ đề>/<family>' → spec (theme, taxonomy_key, scale, priority, intent)."""
    meta = {}
    for audit in test_dir.glob("*/*/_audit.json"):
        fam = f"{audit.parent.parent.name}/{audit.parent.name}"
        try:
            spec = json.loads(audit.read_text(encoding="utf-8")).get("family_spec") or {}
        except (OSError, ValueError):
            spec = {}
        meta[fam] = {
            "theme": audit.parent.parent.name,
            "taxonomy_key": spec.get("taxonomy_key") or f"(hidden) {spec.get('name', fam)}",
            "scale": spec.get("scale", "?"),
            "priority": spec.get("priority", "?"),
            "intent": spec.get("test_intent", ""),
        }
    return meta


def run_problem(problem, out_root: Path, mat_root: Path, cfg: dict, args) -> None:
    test_dir = out_root / problem.id
    vpath = test_dir / "verdicts.json"
    if not vpath.exists():
        print(f"[{problem.id}] bỏ qua — chưa có verdicts.json")
        return
    verdicts = {v["label"]: v for v in json.loads(vpath.read_text(encoding="utf-8"))}

    tests = collect_tests_lazy(test_dir, int(cfg.get("max_tests") or 0),
                               max_per_family=int(cfg.get("files_per_family") or 0))
    result = json.loads((test_dir / "result.json").read_text(encoding="utf-8"))
    if result.get("n_tests") and result["n_tests"] != len(tests):
        print(f"[{problem.id}] CẢNH BÁO: dựng lại {len(tests)} test, lượt gốc có "
              f"{result['n_tests']} — cấu hình khác lượt chấm gốc")

    pdir = mat_root / problem.id
    pdir.mkdir(parents=True, exist_ok=True)
    rows_path = pdir / "rows.jsonl"
    done: dict[str, dict] = {}
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if len(r.get("cells", "")) == len(tests) or r.get("error"):
                    done[r["label"]] = r

    subs = [s for s in problem.correct + problem.incorrect if s.label in verdicts]
    todo, inferred = [], []
    for s in subs:
        v = verdicts[s.label]
        if any(str(v.get("status", "")).startswith(x) for x in UNMEASURABLE):
            continue                                   # EXCLUDED ở lượt gốc
        if s.label in done:
            continue
        if s.is_correct and v.get("accepted") and not args.rejudge_accepted:
            inferred.append({"label": s.label, "is_correct": True,
                             "cells": PASS * len(tests), "error": "", "inferred": True})
        else:
            todo.append(s)

    lock = threading.Lock()
    with rows_path.open("a", encoding="utf-8") as fh:
        for r in inferred:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            done[r["label"]] = r
        fh.flush()

        print(f"[{problem.id}] {len(tests)} test | chạy {len(todo)} bài nộp "
              f"(suy ra {len(inferred)} bài đúng đã AC, đã có {len(done) - len(inferred)})",
              flush=True)
        t0 = time.time()
        n = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(judge_full, s, tests, problem, args.chunk): s for s in todo}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"label": s.label, "is_correct": s.is_correct, "cells": "",
                         "error": f"{type(e).__name__}: {e}"[:300]}
                with lock:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[r["label"]] = r
                n += 1
                el = time.time() - t0
                print(f"\r    {n}/{len(todo)} — {el:.0f}s, còn ~{el / n * (len(todo) - n):.0f}s   ",
                      end="", file=sys.stderr, flush=True)
        if todo:
            print(file=sys.stderr)

    meta = _family_meta(test_dir)
    matrix = {
        "id": problem.id,
        "title": problem.title,
        "tests": [{"name": t.name, **meta.get("/".join(t.name.split("/")[:2]), {})}
                  for t in tests],
        "rows": [done[l] for l in sorted(done)],
        "legend": {PASS: "pass", WA: "wrong answer", TLE: "time limit", RE: "runtime error",
                   MLE: "memory limit", OTHER: "khác"},
    }
    (pdir / "matrix.json").write_text(json.dumps(matrix, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Phân tích
# --------------------------------------------------------------------------- #

def greedy_cover(kills: list[set[int]], targets: set[int]) -> list[int]:
    """Tập test nhỏ (tham lam) mà vẫn bắt được mọi bài nộp trong `targets`."""
    left, picked = set(targets), []
    while left:
        best = max(range(len(kills)), key=lambda j: len(kills[j] & left))
        gain = kills[best] & left
        if not gain:
            break
        picked.append(best)
        left -= gain
    return picked


def analyze_problem(mat_path: Path, verdicts_path: Path, seed: int = 0) -> dict:
    m = json.loads(mat_path.read_text(encoding="utf-8"))
    tests = m["tests"]
    rows = [r for r in m["rows"] if r.get("cells") and len(r["cells"]) == len(tests)]
    errors = [r["label"] for r in m["rows"] if r.get("error")]
    inc = [i for i, r in enumerate(rows) if not r["is_correct"]]
    cor = [i for i, r in enumerate(rows) if r["is_correct"]]
    T = len(tests)

    # kills[j] = các bài SAI rớt ở test j; fps[j] = các bài ĐÚNG rớt ở test j
    kills = [{i for i in inc if rows[i]["cells"][j] != PASS} for j in range(T)]
    fps = [{i for i in cor if rows[i]["cells"][j] != PASS} for j in range(T)]
    caught = set().union(*kills) if kills else set()
    solo = {}
    for i in caught:
        who = [j for j in range(T) if i in kills[j]]
        if len(who) == 1:
            solo[i] = who[0]

    # Đối chiếu với lượt chấm gốc (dừng sớm): test rớt đầu tiên có trùng không?
    agree = total = 0
    if verdicts_path.exists():
        orig = {v["label"]: v for v in json.loads(verdicts_path.read_text(encoding="utf-8"))}
        name_idx = {t["name"]: j for j, t in enumerate(tests)}
        for r in rows:
            v = orig.get(r["label"])
            if not v or r.get("inferred"):
                continue
            total += 1
            first = next((j for j, c in enumerate(r["cells"]) if c != PASS), None)
            if v.get("accepted"):
                agree += first is None
            else:
                agree += first is not None and first == name_idx.get(v.get("failed_on"))

    per_test = []
    for j, t in enumerate(tests):
        per_test.append({
            **t, "kills": len(kills[j]), "fp": len(fps[j]),
            "unique_kills": sum(1 for i, jj in solo.items() if jj == j),
            "kill_by": dict(sorted(
                ((c, sum(1 for i in kills[j] if rows[i]["cells"][j] == c))
                 for c in (WA, TLE, RE, MLE, OTHER)), key=lambda x: -x[1])),
        })

    # Bài SAI "khó": chỉ ≤10% số test bắt được. Bài rớt ở gần như mọi test (in sai
    # định dạng, sai ngay test nhỏ) làm test nào cũng "có bắt" — không phân biệt
    # được test tốt với test thường. Đếm riêng nhóm khó mới thấy test nào có giá trị.
    hard = {i for i in caught
            if sum(1 for j in range(T) if i in kills[j]) <= max(1, T // 10)}

    def group(key: str) -> dict:
        g: dict[str, dict] = {}
        for j, t in enumerate(tests):
            k = t.get(key) or "?"
            e = g.setdefault(k, {"tests": 0, "killer_tests": 0, "_k": set(), "_fp": set(),
                                 "unique_kills": 0, "families": set()})
            e["tests"] += 1
            e["killer_tests"] += bool(kills[j])
            e["_k"] |= kills[j]
            e["_fp"] |= fps[j]
            e["unique_kills"] += per_test[j]["unique_kills"]
            e["families"].add("/".join(t["name"].split("/")[:2]))
        out = {}
        for k, e in g.items():
            # Chỉ family này bắt được (loại bỏ mọi test KHÁC nhóm thì mất bài đó)
            others = set().union(*(kills[j] for j, t in enumerate(tests)
                                   if (t.get(key) or "?") != k)) if T else set()
            out[k] = {"tests": e["tests"], "families": len(e["families"]),
                      "killer_tests": e["killer_tests"], "kills": len(e["_k"]),
                      "kill_share": round(len(e["_k"]) / len(inc), 4) if inc else 0.0,
                      "exclusive_kills": len(e["_k"] - others),
                      "hard_kills": len(e["_k"] & hard),
                      "fp": len(e["_fp"])}
        return out

    # Thu gọn bằng set-cover + kiểm chứng chéo: chọn test trên một nửa bài SAI,
    # đo recall trên nửa còn lại (không nhìn thấy lúc chọn).
    cover = greedy_cover(kills, caught)
    rng = random.Random(seed)
    cv = []
    for _ in range(20):
        sh = inc[:]
        rng.shuffle(sh)
        a, b = set(sh[:len(sh) // 2]), set(sh[len(sh) // 2:])
        pick = greedy_cover([k & a for k in kills], caught & a)
        got = set().union(*(kills[j] for j in pick)) if pick else set()
        full_b = caught & b
        cv.append({"size": len(pick),
                   "recall_vs_full": (len(got & full_b) / len(full_b)) if full_b else 1.0})
    killer_tests = [j for j in range(T) if kills[j]]
    fp_all = set().union(*fps) if fps else set()
    fp_cover = set().union(*(fps[j] for j in cover)) if cover else set()

    return {
        "id": m["id"], "title": m.get("title"),
        "n_tests": T, "n_correct": len(cor), "n_incorrect": len(inc),
        "rows_with_error": errors,
        "caught_full": len(caught),
        "recall_full": round(len(caught) / len(inc), 4) if inc else 0.0,
        "fp_full": len(fp_all),
        "killer_tests": len(killer_tests),
        "zero_kill_tests": T - len(killer_tests),
        "hard_incorrect": len(hard),
        "unique_kill_tests": sum(1 for p in per_test if p["unique_kills"]),
        "greedy_cover": {"size": len(cover), "tests": [tests[j]["name"] for j in cover],
                         "fp_kept": len(fp_cover)},
        "greedy_cover_cv": {
            "mean_size": round(sum(c["size"] for c in cv) / len(cv), 1),
            "mean_recall_vs_full": round(sum(c["recall_vs_full"] for c in cv) / len(cv), 4),
            "min_recall_vs_full": round(min(c["recall_vs_full"] for c in cv), 4),
        } if inc else {},
        "first_fail_agreement": {"agree": agree, "total": total},
        "by_theme": group("theme"),
        "by_taxonomy_key": group("taxonomy_key"),
        "by_scale": group("scale"),
        "by_priority": group("priority"),
        "per_test": per_test,
    }


def _merge(analyses: list[dict], key: str) -> dict:
    agg: dict[str, dict] = {}
    for a in analyses:
        for k, e in a[key].items():
            g = agg.setdefault(k, {"problems": 0, "problems_with_kill": 0, "problems_exclusive": 0,
                                   "tests": 0, "families": 0, "killer_tests": 0, "kills": 0,
                                   "incorrect_total": 0, "exclusive_kills": 0, "hard_kills": 0,
                                   "hard_total": 0, "fp": 0})
            g["problems"] += 1
            g["problems_with_kill"] += e["kills"] > 0
            g["problems_exclusive"] += e["exclusive_kills"] > 0
            for f in ("tests", "families", "killer_tests", "kills", "exclusive_kills",
                      "hard_kills", "fp"):
                g[f] += e[f]
            g["incorrect_total"] += a["n_incorrect"]
            g["hard_total"] += a["hard_incorrect"]
    for g in agg.values():
        g["killer_test_rate"] = round(g["killer_tests"] / g["tests"], 4) if g["tests"] else 0.0
        g["kill_share"] = round(g["kills"] / g["incorrect_total"], 4) if g["incorrect_total"] else 0.0
        g["hard_share"] = round(g["hard_kills"] / g["hard_total"], 4) if g["hard_total"] else 0.0
        g["hard_kills_per_family"] = round(g["hard_kills"] / g["families"], 3) if g["families"] else 0.0
    return dict(sorted(agg.items(), key=lambda kv: (-kv[1]["exclusive_kills"],
                                                    -kv[1]["hard_kills"], -kv[1]["kill_share"])))


def _write_csv(path: Path, table: dict, first: str) -> None:
    if not table:
        return
    cols = list(next(iter(table.values())).keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([first] + cols)
        for k, e in table.items():
            w.writerow([k] + [e[c] for c in cols])


def write_report(mat_root: Path, out_root: Path) -> None:
    analyses = []
    for mp in sorted(mat_root.glob("*/matrix.json")):
        a = analyze_problem(mp, out_root / mp.parent.name / "verdicts.json")
        (mp.parent / "analysis.json").write_text(
            json.dumps(a, ensure_ascii=False, indent=2), encoding="utf-8")
        analyses.append(a)
    if not analyses:
        print("Chưa có matrix.json nào.")
        return

    report = {
        "problems": [{k: v for k, v in a.items()
                      if k not in ("per_test", "by_theme", "by_taxonomy_key",
                                   "by_scale", "by_priority")} for a in analyses],
        "by_theme": _merge(analyses, "by_theme"),
        "by_taxonomy_key": _merge(analyses, "by_taxonomy_key"),
        "by_scale": _merge(analyses, "by_scale"),
        "by_priority": _merge(analyses, "by_priority"),
    }
    (mat_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    _write_csv(mat_root / "by_taxonomy_key.csv", report["by_taxonomy_key"], "taxonomy_key")
    _write_csv(mat_root / "by_theme.csv", report["by_theme"], "theme")
    with (mat_root / "tests.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem", "test", "theme", "taxonomy_key", "scale", "priority",
                    "kills", "unique_kills", "fp", "kill_by"])
        for a in analyses:
            for t in a["per_test"]:
                w.writerow([a["id"], t["name"], t.get("theme"), t.get("taxonomy_key"),
                            t.get("scale"), t.get("priority"), t["kills"],
                            t["unique_kills"], t["fp"],
                            " ".join(f"{k}={v}" for k, v in t["kill_by"].items() if v)])

    L = ["# Ma trận đầy đủ test × bài nộp", "",
         "Mọi test chạy cho mọi bài nộp, không dừng sớm. `kills` = số bài SAI rớt ở "
         "test/nhóm đó; `exclusive` = số bài SAI CHỈ nhóm đó bắt được (bỏ nhóm là mất); "
         "`sai khó` = bài SAI chỉ bị ≤10% số test bắt.", "",
         "## Theo bài", "",
         "| Bài | test | sai | bắt được | sai khó | recall | FP | test có bắt | test bắt độc nhất | "
         "set-cover | CV: cỡ / recall TB / min | khớp lượt gốc |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in analyses:
        cv = a.get("greedy_cover_cv") or {}
        fa = a["first_fail_agreement"]
        L.append(f"| {a['id']} | {a['n_tests']} | {a['n_incorrect']} | {a['caught_full']} | "
                 f"{a['hard_incorrect']} | {a['recall_full']:.3f} | {a['fp_full']} | {a['killer_tests']} | "
                 f"{a['unique_kill_tests']} | {a['greedy_cover']['size']} | "
                 f"{cv.get('mean_size', '-')} / {cv.get('mean_recall_vs_full', 0):.3f} / "
                 f"{cv.get('min_recall_vs_full', 0):.3f} | {fa['agree']}/{fa['total']} |")

    def table(title: str, d: dict, limit: int | None = None) -> None:
        L.extend(["", f"## {title}", "",
                  "| nhóm | bài | family | test | test có bắt (%) | kill share | sai khó bắt được (share) | "
                  "exclusive | bài có exclusive | FP |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
        for k, e in list(d.items())[:limit]:
            L.append(f"| {k} | {e['problems']} | {e['families']} | {e['tests']} | "
                     f"{e['killer_tests']} ({e['killer_test_rate'] * 100:.0f}%) | "
                     f"{e['kill_share'] * 100:.1f}% | {e['hard_kills']} ({e['hard_share'] * 100:.0f}%) | "
                     f"{e['exclusive_kills']} | "
                     f"{e['problems_exclusive']} | {e['fp']} |")

    table("Theo chủ đề", report["by_theme"])
    table("Theo scale", report["by_scale"])
    table("Theo priority (nhãn LLM)", report["by_priority"])
    table("Theo taxonomy_key (40 đầu, xếp theo exclusive)", report["by_taxonomy_key"], 40)
    (mat_root / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Đã ghi {mat_root / 'report.md'}, report.json, *.csv")


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Ma trận đầy đủ test × bài nộp (không dừng sớm)")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="thư mục test đã sinh (chỉ đọc)")
    ap.add_argument("--matrix-out", default=str(DEFAULT_MATRIX))
    ap.add_argument("--ids", default="", help="mặc định: mọi bài có verdicts.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=25, help="số test mỗi lần docker exec")
    ap.add_argument("--rejudge-accepted", action="store_true",
                    help="chạy lại cả bài ĐÚNG đã AC thay vì suy ra hàng toàn pass")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    out_root, mat_root = Path(args.out), Path(args.matrix_out)
    mat_root.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        from local_judge import container_ready
        ok, msg = container_ready()
        if not ok:
            sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")
        ids = [x.strip() for x in args.ids.split(",") if x.strip()] or sorted(
            p.parent.name for p in out_root.glob("*/verdicts.json"))
        cfg = _load_config(out_root)
        print(f"Cấu hình tập test lấy từ lượt gốc: files_per_family="
              f"{cfg.get('files_per_family')}, max_tests={cfg.get('max_tests')}")
        problems, missing = load_problems(args.xlsx, args.dataset, ids)
        if missing:
            print(f"Không ghép được: {missing}")
        for p in sorted(problems, key=lambda p: p.id):
            run_problem(p, out_root, mat_root, cfg, args)

    write_report(mat_root, out_root)


if __name__ == "__main__":
    main()
