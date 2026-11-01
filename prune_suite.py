"""
BỘ TEST UPDATE (ours_pruned): bỏ khỏi bộ `ours` mọi test KHÔNG loại được bài nộp sai nào.

Dùng lại kết quả vòng judge trên pool lớn (feedback_round.py, 150 S+ / 150 S−):
  1. đáp án đồng thuận từng test lấy từ lượt chạy S+ đã lưu đệm (eval/runs/<ID>/ours.jsonl);
  2. vòng judge chấm S− có DỪNG SỚM nên không biết test nào giết S− nào → chạy lại ĐẦY ĐỦ
     các S− đã qua test mẫu và bị bộ ours loại, trên mọi test hợp lệ
     (đệm: eval/runs/<ID>/ours_negfull.jsonl). S− lọt không giết được test nào nên khỏi chạy;
     S− trượt test mẫu đã bị test mẫu loại, không phụ thuộc bộ ours;
  3. giữ test hợp lệ làm ít nhất một S− trên trượt; ghi bộ mới vào eval/suites/ours_pruned/<ID>/
     và kết quả (cùng định dạng judge_bigpool.json) vào eval/runs/<ID>/judge_bigpool_ours_pruned.json.

Bỏ test không giết S− nào không đổi TNR (đáp án mỗi test độc lập với test khác), chỉ có thể
tăng TPR. LƯU Ý: việc chọn test dùng nhãn S− của chính pool đánh giá — báo cáo phải ghi rõ.

    python prune_suite.py                  # mọi bài đã có judge_bigpool.json
    python prune_suite.py --report-only    # chỉ tổng hợp từ đệm
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from feedback_round import (EVAL, judge_config, judge_path, load_context, results_of,
                            run_cached, wait_for_memory)
from pipelines.consensus import PASS, RunResult, build_matrix, cell

def prune_problem(pid: str, args) -> dict | None:
    src, SUITE = args.suite, args.out_suite
    jp = judge_path(pid, src)
    if not jp.exists():
        print(f"[{pid}] bỏ: chưa có {jp.name}")
        return None
    j = json.loads(jp.read_text(encoding="utf-8"))
    ctx = load_context(pid, args)
    if ctx is None or not ctx["suites"].get(src):
        return None
    if j.get("config") != judge_config(ctx, args, src):
        print(f"[{pid}] bỏ: {jp.name} không khớp cấu hình")
        return None
    pool, by_label, kind, eps = ctx["pool"], ctx["by_label"], ctx["kind"], ctx["eps"]
    ours = ctx["suites"][src]
    gated = j["positives"]
    r_o = run_cached(pid, src, ours, [by_label[l] for l in gated], pool, args)   # đệm sẵn
    m_o = build_matrix(src, [t.name for t in ours], results_of(r_o, gated),
                       set(gated), kind, eps, args.min_support)
    valid = [i for i, c in enumerate(m_o.consensus) if c.valid]
    vt, vc = [ours[i] for i in valid], [m_o.consensus[i] for i in valid]
    survivors = set(j["survivors"])
    killed0 = [l for l in j["negatives_past_samples"] if l not in survivors]
    if args.report_only:
        from run_consensus_eval import load_runs, tests_signature
        runs = load_runs(EVAL / "runs" / pid / f"{src}_negfull.jsonl", tests_signature(vt))
        if len(runs) < len(killed0):
            return None
    else:
        wait_for_memory(args.min_free_gb)
        runs = run_cached(pid, f"{src}_negfull", vt, [by_label[l] for l in killed0], pool, args)
    # test nào làm S− nào trượt
    kills = [set() for _ in vt]
    no_result = []
    for l in killed0:
        r = runs.get(l)
        if not r or r.get("error"):
            no_result.append(l)
            continue
        for k, (x, c) in enumerate(zip(r["results"], vc)):
            if cell(RunResult.from_json(x), c, kind, eps) != PASS:
                kills[k].add(l)
    keep = [k for k in range(len(vt)) if kills[k]]
    killed = set().union(*(kills[k] for k in keep)) if keep else set()
    # S− không có kết quả chạy đầy đủ (lỗi môi trường) vẫn tính là bị loại như vòng judge
    killed |= set(no_result)
    new_surv = [l for l in j["negatives_past_samples"] if l not in killed]
    keep_idx = [valid[k] for k in keep]
    pos_failed = [l for l in gated
                  if any(cell(RunResult.from_json(r_o[l]["results"][i]), m_o.consensus[i], kind, eps)
                         != PASS for i in keep_idx)]
    out_dir = EVAL / "suites" / SUITE / pid
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for n, i in enumerate(keep_idx):
        shutil.copyfile(ours[i].input_path, out_dir / f"input_{n:03d}.txt")
    (out_dir / "_source.json").write_text(json.dumps(
        {"from": src, "kept": [ours[i].name for i in keep_idx]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    neg = j["negatives"]
    res = {"id": pid, "suite": SUITE, "config": j["config"], "positives": gated, "negatives": neg,
           "negatives_past_samples": j["negatives_past_samples"], "survivors": new_surv,
           "positives_failed": pos_failed,
           "TPR": (len(gated) - len(pos_failed)) / len(gated) if gated else None,
           "TNR": (len(neg) - len(new_surv)) / len(neg) if neg else None,
           "invalid_tests": 0, "n_tests": len(keep_idx), "n_tests_before": len(ours),
           "n_valid_before": len(valid), "negfull_no_result": no_result}
    judge_path(pid, SUITE).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{pid}] {len(ours)} test → {len(keep_idx)}  TPR {j['TPR']:.3f} → {res['TPR']:.3f}  "
          f"TNR {j['TNR']:.3f} → {res['TNR']:.3f}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Bỏ test không loại được S− nào khỏi bộ ours")
    ap.add_argument("--ids", default="")
    ap.add_argument("--dataset", default=str(Path(__file__).parent))
    ap.add_argument("--max-per-family", type=int, default=1)
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--k-pos", type=int, default=150)
    ap.add_argument("--k-neg", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--min-free-gb", type=float, default=1.5)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--suite", default="ours",
                    help="bộ cần lọc: ours, hoặc bộ sinh với k khác ở eval/<tên>/ (vd. x2)")
    ap.add_argument("--k", type=int, default=0,
                    help="số tệp mỗi họ của --suite (như --gen-suites tên:k của feedback_round)")
    ap.add_argument("--out-suite", default="",
                    help="tên bộ đã lọc (mặc định <suite>_pruned)")
    args = ap.parse_args()
    args.out_suite = args.out_suite or f"{args.suite}_pruned"
    # load_context của feedback_round cần; ours luôn nạp để chữ ký cấu hình khớp vòng judge
    args.suites = ["ours"] + ([args.suite] if args.suite != "ours" else [])
    args.gen_suites = {args.suite: args.k} if args.suite != "ours" else {}
    jname = judge_path("_", args.suite).name
    ids = ([x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else
           sorted(p.parent.name for p in (EVAL / "runs").glob(f"*/{jname}")))
    if not args.report_only:
        from local_judge import container_ready
        ok, msg = container_ready()
        if not ok:
            sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")
    for pid in ids:
        try:
            prune_problem(pid, args)
        except Exception as e:
            print(f"[{pid}] LỖI {type(e).__name__}: {e}", flush=True)
    write_summary(ids, args.suite, args.out_suite)


def write_summary(ids: list[str], src: str = "ours", SUITE: str = "ours_pruned") -> None:
    """Macro theo bài cho CC-O / ours / ours_pruned, chỉ trên bài cả ba bộ có kết quả.
    Ghi eval/prune_summary.json và slides/prune_numbers.tex (slide \\input file này)."""
    def load(pid, suite):
        p = judge_path(pid, suite)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    rows = [(o, x, c) for pid in ids if (o := load(pid, src)) and (x := load(pid, SUITE))
            and (c := load(pid, "codecontests_o"))]
    if not rows:
        print("Chưa có bài nào đủ ba bộ.")
        return

    def stats(js: list[dict]) -> dict:
        tpr = [j["TPR"] for j in js if j["TPR"] is not None]
        tnr = [j["TNR"] for j in js if j["TNR"] is not None]
        hard = [(len(j["negatives_past_samples"]) - len(j["survivors"])) / len(j["negatives_past_samples"])
                for j in js if j["negatives_past_samples"]]
        return {"TPR": 100 * sum(tpr) / len(tpr), "TNR": 100 * sum(tnr) / len(tnr),
                "TNRhard": 100 * sum(hard) / len(hard),
                "Sneg": sum(len(j["survivors"]) for j in js), "Nneg": sum(len(j["negatives"]) for j in js),
                "Spos": sum(len(j["positives_failed"]) for j in js),
                "Npos": sum(len(j["positives"]) for j in js),
                "Tests": sum(j["n_tests"] for j in js) / len(js), "TestsSum": sum(j["n_tests"] for j in js)}
    s = {"n": len(rows), "cco": stats([c for _, _, c in rows]), "ours": stats([o for o, _, _ in rows]),
         "pruned": stats([x for _, x, _ in rows])}
    s["pruned"]["Valid"] = sum(x["n_valid_before"] for _, x, _ in rows)
    s["tpr_up"] = sum(x["TPR"] > o["TPR"] for o, x, _ in rows)
    if src != "ours":          # slide chỉ dùng số của bộ ours
        out = EVAL / f"prune_summary_{SUITE}.json"
        out.write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(json.dumps(s, indent=1))
        print(f"Đã ghi {out}")
        return
    (EVAL / "prune_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    L = [f"% sinh bởi code_paper/prune_suite.py — {len(rows)} bài", f"\\def\\PrN{{{len(rows)}}}"]
    for key, tag in (("cco", "C"), ("ours", "O"), ("pruned", "P")):
        d = s[key]
        L += [f"\\def\\Pr{tag}TPR{{{d['TPR']:.1f}}}", f"\\def\\Pr{tag}TNR{{{d['TNR']:.1f}}}",
              f"\\def\\Pr{tag}Hard{{{d['TNRhard']:.1f}}}", f"\\def\\Pr{tag}Sneg{{{d['Sneg']}}}",
              f"\\def\\Pr{tag}Spos{{{d['Spos']}}}", f"\\def\\Pr{tag}Tests{{{d['Tests']:.0f}}}",
              f"\\def\\Pr{tag}TestsSum{{{d['TestsSum']}}}"]
    L += [f"\\def\\PrNneg{{{s['ours']['Nneg']}}}", f"\\def\\PrNpos{{{s['ours']['Npos']}}}",
          f"\\def\\PrValid{{{s['pruned']['Valid']}}}", f"\\def\\PrTPRup{{{s['tpr_up']}}}",
          f"\\def\\PrDrop{{{100 * (1 - s['pruned']['TestsSum'] / s['ours']['TestsSum']):.0f}}}"]
    out = Path(__file__).parent.parent / "slides" / "prune_numbers.tex"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(s, indent=1))
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
