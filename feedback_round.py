"""
VÒNG FEEDBACK (bài tập trên lớp — KHÔNG thuộc paper, không nối vào run_experiment.py).

Bộ test `ours` sinh ở lượt đầu có thể để lọt vài bài nộp SAI (S−). Hai vòng, chạy
TUẦN TỰ: vòng JUDGE chấm XONG mọi bài (bước 1–2, không gọi LLM); sau đó vòng FEEDBACK
chỉ chạy cho những bài có S− lọt vòng judge (bước 3–5).
  1. lấy pool LỚN (mặc định 150 S+ / 150 S−, chứa pool 12/20 của paper); chấm test mẫu,
     S+ chạy hết bộ `ours` (chốt đáp án), S− chạy từng khúc và dừng ở test trượt đầu tiên;
  2. tìm S− "sống sót": qua test mẫu và qua MỌI test hợp lệ (đồng thuận S+) của `ours`;
  3. chia S− sống sót thành nhóm FEEDBACK và nhóm GIỮ LẠI (holdout) — chỉ nhóm
     feedback được đưa cho LLM, nhóm giữ lại đo xem test mới có tổng quát không;
  4. với mỗi S− feedback: đưa đề + lời giải đúng + lời giải sai cho LLM, xin test
     (input viết tay hoặc chương trình Python in ra input) làm lời giải sai trượt;
     test phải qua validator của bài; đáp án vẫn do đa số S+ quyết định. Test chỉ được
     GIỮ khi đồng thời (a) mọi S+ đã AC bộ ours gốc vẫn AC trên nó và (b) nó làm ít nhất
     một S− lọt trượt — nên TPR không đổi. Test bị loại / chưa giết được thì gửi phản
     hồi (kèm lý do) cho LLM và thử lại (--rounds);
  5. báo cáo TNR trước/sau trên nhóm feedback, nhóm giữ lại, toàn bộ S−, và TPR.

Nơi ghi:
  * phần KHÔNG thuộc feedback — chấm test mẫu và bộ `ours` gốc — ghi CHUNG vào
    eval/runs/<ID>/ (samples.jsonl, ours.jsonl: cùng định dạng + chữ ký với
    run_consensus_eval.py nên pha chấm của paper dùng lại được; ours_neg_early.jsonl:
    S− chấm có dừng sớm);
  * phần feedback — test sinh thêm, kết quả chấm trên chúng, result.json, report.md,
    log LLM — ghi RIÊNG vào feedback_class/ ở gốc dự án, ngoài eval/.
Container chấm chỉ mount eval/, nên test feedback được gửi vào bằng NỘI DUNG (stdins).

Cách chạy (cần tcgen-judge + chat2api; NÊN chạy khi pha sinh chính đã dừng — máy 16 GB):
    python feedback_round.py --ids 1000_A,1003_A
    python feedback_round.py                    # mọi bài đã sinh xong trong eval/ours
    python feedback_round.py --report-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from pipelines.consensus import MIN_AGREEMENT, PASS, RunResult, build_matrix, cell
from pipelines.dataset import load_problems_by_id
from pipelines.execution import LANG, run_batch
from pipelines.llm import chat_messages, extract_tag, set_usage_log
from pipelines.suites import SuiteTest, scan_suite
from pipelines.validation import sanity_check, validate_inputs
from run_benchmark import sample_submissions
from local_judge import to_container_path
from pipelines.benchmark import UNMEASURABLE
from run_consensus_eval import FLOAT_STDOUT_CAP, load_runs, run_submission, tests_signature

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"
OUT = ROOT / "feedback_class"          # NGOÀI eval/ — không lẫn với kết quả paper
CODE_CAP = 12_000                 # ký tự mã nguồn tối đa đưa vào prompt
GEN_CPU_S = 20.0
GEN_MEMORY_KB = 1024 * 1024

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


# --------------------------------------------------------------------------- #
# Chấm: bộ gốc → eval/runs/<ID>/ (chung); bộ feedback (fb_*) → feedback_class/<ID>/runs/
# --------------------------------------------------------------------------- #

def run_cached(pid: str, name: str, tests: list[SuiteTest], subs: list, pool: dict,
               args) -> dict[str, dict]:
    """Kết quả mọi bài nộp trên `tests`, có lưu đệm (xem runs_dir)."""
    if not tests:
        return {s.label: {"results": []} for s in subs}
    sig = tests_signature(tests)
    path = runs_dir(pid, name) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_runs(path, sig)
    todo = [s for s in subs if s.label not in done]
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as ex:
            for s, r in zip(todo, ex.map(lambda s: _safe_run(s, tests, pool, args), todo)):
                if r.get("error", "").startswith(("System Error", "Internal Error")):
                    continue
                rec = {"label": s.label, "sig": sig, **r}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[s.label] = rec
    return done


def runs_dir(pid: str, name: str) -> Path:
    """Bộ test feedback (fb_*) → feedback_class/ (riêng); bộ gốc → eval/runs/ (chung)."""
    return OUT / pid / "runs" if name.startswith("fb_") else EVAL / "runs" / pid


def _safe_run(sub, tests, pool, args) -> dict:
    try:
        if all(to_container_path(t.input_path) for t in tests):
            return run_submission(sub, tests, pool, args.chunk)
        return run_texts(sub, tests, pool)
    except Exception as e:
        return {"error": f"System Error: {type(e).__name__}: {e}"[:300]}


def run_texts(sub, tests: list[SuiteTest], pool: dict) -> dict:
    """Như run_submission nhưng gửi NỘI DUNG input (test nằm ngoài thư mục mount)."""
    tl, mem = pool["time_limit_s"], pool["memory_limit_kb"]
    cap = FLOAT_STDOUT_CAP if pool["checker_kind"] == "float" else 0
    texts = [Path(t.input_path).read_text(encoding="utf-8") for t in tests]
    res = run_batch(sub.judge_code, sub.language_id, texts, cpu_time_limit=tl,
                    memory_limit_kb=mem, timeout=int(len(texts) * max(5.0, tl * 2) + 180),
                    digest=True, stdout_return_cap=cap)
    results = []
    for r in res:
        status = r.get("status", "")
        if any(status.startswith(x) for x in UNMEASURABLE):
            return {"error": f"{status}: {(r.get('stderr') or '')[:200]}"}
        out = r.get("stdout") if cap and not r.get("stdout_truncated") else None
        results.append(RunResult(status, bool(r.get("ok")), r.get("digest", ""), out).to_json())
    return {"results": results}


def free_commit_gb() -> float | None:
    """Commit còn trống (RAM + pagefile) trên Windows; None nếu không đo được."""
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MS(); m.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPageFile / 2 ** 30
    except Exception:
        return None


def wait_for_memory(min_gb: float) -> None:
    """Máy 16 GB chạy chung pha sinh + Docker: commit cạn thì CHỜ trước khi chấm bài mới
    (16/10: commit còn 0,3 GB, Claude Code tự dừng vòng judge hai lần)."""
    warned = False
    while (free := free_commit_gb()) is not None and free < min_gb:
        if not warned:
            print(f"  [bộ nhớ] commit trống {free:.1f} GB < {min_gb} GB — chờ ({time.strftime('%H:%M')})",
                  flush=True)
            warned = True
        time.sleep(60)
    if warned:
        print(f"  [bộ nhớ] đủ rồi ({free_commit_gb():.1f} GB) — chấm tiếp", flush=True)


EARLY_CHUNKS = (5, 15, 30)       # cỡ các khúc test đầu khi chấm S− có dừng sớm; sau đó 50


def judge_early(pid: str, tests: list[SuiteTest], cons: list, subs: list, pool: dict,
                args, suite: str = "ours") -> dict[str, str]:
    """
    S− trên các test HỢP LỆ của bộ: "killed" | "survived" | "error". Chạy từng khúc
    (mỗi khúc một docker exec) và dừng ngay khi có test trượt — đa số S− trượt sớm
    nên rẻ hơn nhiều so với chạy hết. Lưu đệm CHUNG ở eval/runs/<ID>/ours_neg_early.jsonl.
    """
    kind, eps = pool["checker_kind"], pool["checker_eps"]
    valid = [j for j, c in enumerate(cons) if c.valid]
    vt, vc = [tests[j] for j in valid], [cons[j] for j in valid]
    h = hashlib.sha256(tests_signature(vt).encode())
    for c in vc:
        h.update((c.expected.digest or "").encode())
    sig = h.hexdigest()[:16]
    path = EVAL / "runs" / pid / f"{suite}_neg_early.jsonl"
    done = {l: r["verdict"] for l, r in load_runs(path, sig).items()}

    def one(sub) -> tuple[str, str]:
        i, k = 0, 0
        while i < len(vt):
            n = EARLY_CHUNKS[k] if k < len(EARLY_CHUNKS) else 50
            k += 1
            try:
                r = run_submission(sub, vt[i:i + n], pool, n)
            except Exception as e:
                return "system", f"{type(e).__name__}: {e}"[:300]
            if r.get("error"):
                # Máy chấm hỏng (Docker khởi động lại…) KHÔNG phải lỗi của bài nộp: không
                # lưu đệm để lần sau chấm lại. 17/10: 124 S− của 1004_F bị lưu "error"
                # vì "Internal Server Error for API" và bị loại oan khỏi bộ CodeContests-O.
                if r["error"].startswith(("System Error", "Internal Error")):
                    return "system", r["error"]
                return "error", r["error"]
            for x, c in zip(r["results"], vc[i:i + n]):
                if cell(RunResult.from_json(x), c, kind, eps) != PASS:
                    return "killed", ""
            i += n
        return "survived", ""

    todo = [s for s in subs if s.label not in done]
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as ex:
            for s, (v, err) in zip(todo, ex.map(one, todo)):
                if v == "system":             # lỗi máy chấm — không ghi, lần sau chấm lại
                    continue
                fh.write(json.dumps({"label": s.label, "sig": sig, "verdict": v, "error": err},
                                    ensure_ascii=False) + "\n")
                done[s.label] = v
    return done


def results_of(runs: dict[str, dict], labels: list[str]) -> dict[str, list[RunResult]]:
    return {l: [RunResult.from_json(x) for x in runs[l]["results"]] for l in labels}


# --------------------------------------------------------------------------- #
# LLM: xin test làm một lời giải sai trượt
# --------------------------------------------------------------------------- #

PROMPT = """You are an expert competitive-programming tester.

A WRONG solution below passes every existing test, but it is incorrect. Your job is to
write NEW test inputs that make the wrong solution produce a wrong answer, crash, or
exceed the time limit ({tl} s), while the correct solution handles them.

## Problem statement
{statement}

## Input guarantees (every test MUST satisfy them — a validator rejects anything else)
{guarantees}

## Correct solution ({oracle_lang})
```
{oracle_code}
```

## Wrong solution ({wrong_lang}) — find its bug
```
{wrong_code}
```

## Existing test themes already passed by the wrong solution
{themes}

First, briefly explain the bug (compare with the correct solution). Then give up to
{k} tests. Each test is ONE <test> block containing EITHER
  <input>the exact input file</input>              (for small tests), OR
  <python>a Python 3 program that prints exactly one input file to stdout</python>
                                                    (for large tests; no file I/O, no
                                                     external libraries, seed any randomness).
The input must follow the input format exactly (no extra text, '\\n' line endings)."""

_TEST_BLOCK = re.compile(r"<test>(.*?)</test>", re.S)


def ask_tests(messages: list[dict]) -> tuple[str, list[dict]]:
    reply = chat_messages(messages, temperature=0.7)
    tests = []
    for block in _TEST_BLOCK.findall(reply) or [reply]:
        if (code := extract_tag(block, "python")) and code.strip():
            tests.append({"kind": "python", "src": code})
        elif (inp := extract_tag(block, "input")) is not None and inp.strip():
            tests.append({"kind": "input", "src": inp})
    return reply, tests


def materialize(tests: list[dict]) -> list[tuple[str | None, str]]:
    """(input, lỗi) cho từng test; chạy chương trình Python trong container."""
    out: list[tuple[str | None, str]] = []
    for t in tests:
        if t["kind"] == "input":
            text = t["src"].strip("\n") + "\n"
            out.append((text, ""))
            continue
        r = run_batch(t["src"], LANG["python"], [""], cpu_time_limit=GEN_CPU_S,
                      memory_limit_kb=GEN_MEMORY_KB, timeout=int(GEN_CPU_S * 3 + 60))[0]
        if not r.get("ok"):
            out.append((None, f"generator {r.get('status')}: {(r.get('stderr') or '')[:600]}"))
        else:
            out.append((r.get("stdout") or "", ""))
    return out


# --------------------------------------------------------------------------- #
# Một bài
# --------------------------------------------------------------------------- #

def split_holdout(labels: list[str], frac: float, pid: str) -> tuple[list[str], list[str]]:
    """Chia tất định theo băm nhãn: (feedback, giữ lại)."""
    def h(l: str) -> float:
        return int(hashlib.sha256(f"{pid}:{l}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    hold = [l for l in labels if h(l) < frac]
    if len(labels) >= 2 and not hold:          # có ≥2 thì giữ lại ít nhất 1
        hold = [min(labels, key=h)]
    if hold == labels:                          # và feedback ít nhất 1
        hold = hold[1:]
    return [l for l in labels if l not in hold], hold


def load_context(pid: str, args) -> dict | None:
    """Đề, pool (lớn) và hai bộ test gốc của một bài."""
    pool = json.loads((EVAL / "pools" / f"{pid}.json").read_text(encoding="utf-8"))
    (problem,), _ = load_problems_by_id(args.dataset, [pid], {pid: pool["oracle"]["label"]})
    by_label = {s.label: s for s in problem.correct + problem.incorrect}
    if args.k_pos > 0 or args.k_neg > 0:
        # Pool LỚN của riêng vòng feedback. Cùng seed + cách lấy mẫu với build_pools.py
        # nên nó CHỨA pool 12/20 của paper (lấy round-robin theo cùng thứ tự).
        pos_l = [s.label for s in sample_submissions(problem.correct, args.k_pos, args.seed)]
        neg_l = [s.label for s in sample_submissions(problem.incorrect, args.k_neg, args.seed)]
    else:
        pos_l, neg_l = pool["positives"], pool["negatives"]
    subs = [by_label[l] for l in pos_l + neg_l if l in by_label]
    kind, eps = pool["checker_kind"], pool["checker_eps"]

    samples = scan_suite(EVAL / "suites" / "samples" / pid)
    ours = scan_suite(EVAL / "ours" / pid, args.max_per_family)
    if not samples or not ours:
        print(f"[{pid}] bỏ: thiếu test mẫu hoặc bộ ours")
        return None
    # Bộ do pipeline sinh với k khác (--gen-suites x2:2): nằm ở eval/<tên>/ theo bố cục
    # chủ đề như ours, cắt k tệp mỗi họ. Bộ còn lại lấy ở eval/suites/<tên>/.
    gen = getattr(args, "gen_suites", {})
    return {"pool": pool, "problem": problem, "by_label": by_label, "pos_l": pos_l,
            "neg_l": neg_l, "subs": subs, "kind": kind, "eps": eps,
            "samples": samples, "ours": ours,
            "suites": {"ours": ours, **{n: (scan_suite(EVAL / n / pid, gen[n]) if n in gen
                                            else scan_suite(EVAL / "suites" / n / pid))
                                        for n in args.suites if n != "ours"}}}


def parse_gen_suites(spec: str) -> dict[str, int]:
    """"x2:2,x3:3" → {"x2": 2, "x3": 3} (tên bộ → số tệp mỗi họ)."""
    out = {}
    for part in (x.strip() for x in spec.split(",")):
        if part:
            name, _, k = part.partition(":")
            out[name.strip()] = int(k or 0)
    return out


def judge_path(pid: str, suite: str = "ours") -> Path:
    """Kết quả VÒNG JUDGE (bộ gốc, pool lớn) — không thuộc feedback nên ghi chung eval/runs/.
    Bộ `ours` giữ tên cũ; bộ khác (vd. codecontests_o) → judge_bigpool_<bộ>.json."""
    name = "judge_bigpool.json" if suite == "ours" else f"judge_bigpool_{suite}.json"
    return EVAL / "runs" / pid / name


def judge_config(ctx: dict, args, suite: str = "ours") -> dict:
    cfg = {"k_pos": args.k_pos, "k_neg": args.k_neg, "seed": args.seed,
           "min_support": args.min_support, "min_agreement": MIN_AGREEMENT,
           "max_per_family": args.max_per_family,
           "ours_sig": tests_signature(ctx["ours"]), "samples_sig": tests_signature(ctx["samples"])}
    if suite != "ours":
        cfg.update(suite=suite, suite_sig=tests_signature(ctx["suites"][suite]))
    return cfg


def judge_problem(pid: str, ctx: dict, args, allow_missing: bool = False,
                  suite: str = "ours") -> dict:
    """VÒNG JUDGE: chấm pool trên test mẫu + một bộ test gốc (mặc định `ours`; hoặc
    baseline như codecontests_o — cùng pool, cùng cách tính), tìm S− lọt. Không gọi LLM."""
    pool, by_label, subs = ctx["pool"], ctx["by_label"], ctx["subs"]
    pos_l, neg_l, kind, eps = ctx["pos_l"], ctx["neg_l"], ctx["kind"], ctx["eps"]
    samples, ours = ctx["samples"], ctx["suites"][suite]
    # 1. test mẫu: mọi bài nộp (rẻ)
    r_s = run_cached(pid, "samples", samples, subs, pool, args)
    ok_s = [s.label for s in subs if s.label in r_s and not r_s[s.label].get("error")]
    m_s = build_matrix("samples", [t.name for t in samples], results_of(r_s, ok_s), set(),
                       kind, eps, answers=[o for _, o in pool["samples"]])
    pos_s = [l for l in pos_l if l in ok_s]
    neg = [l for l in neg_l if l in ok_s]
    # 2. S+ qua test mẫu chạy HẾT bộ ours → đáp án đồng thuận từng test
    gated0 = [l for l in pos_s if m_s.passes_all(l)]
    r_o = run_cached(pid, suite, ours, [by_label[l] for l in gated0], pool, args)
    gated = [l for l in gated0 if l in r_o and not r_o[l].get("error")]
    m_o = build_matrix(suite, [t.name for t in ours], results_of(r_o, gated),
                       set(gated), kind, eps, args.min_support)
    # 3. S− qua test mẫu: chạy từng khúc, DỪNG ở khúc đầu tiên có test trượt
    neg_past0 = [l for l in neg if m_s.passes_all(l)]
    verdict = judge_early(pid, ours, m_o.consensus, [by_label[l] for l in neg_past0], pool, args,
                          suite)
    neg_past = [l for l in neg_past0 if l in verdict and verdict[l] != "error"]
    neg = [l for l in neg if l not in neg_past0 or l in neg_past]     # bỏ S− lỗi môi trường
    survivors = [l for l in neg_past if verdict[l] == "survived"]
    # Máy chấm lỗi (container đang khởi động lại…) → bài nộp không có kết quả. Ghi kết
    # quả thiếu như vậy là sai (16/10: 1047_E, 1053_C ra "S+ 0 S− 0") → báo lỗi để chấm lại.
    missing = ([s.label for s in subs if s.label not in r_s]
               + [l for l in gated0 if l not in r_o] + [l for l in neg_past0 if l not in verdict])
    # Chỉ chấp nhận thiếu khi đã thử lại nhiều lần VÀ phần thiếu rất nhỏ (một bài nộp lỗi
    # lặp lại). Thiếu nhiều = máy chấm đang tắt (Docker khởi động lại…) → luôn chờ, không
    # bao giờ ghi kết quả rỗng.
    if missing and not (allow_missing and len(missing) <= max(1, 0.05 * len(subs))):
        raise RuntimeError(f"máy chấm lỗi — {len(missing)} bài nộp chưa có kết quả, sẽ chấm lại")
    tpr = sum(m_o.passes_all(l) for l in gated) / len(gated) if gated else None
    j = {"id": pid, "suite": suite, "config": judge_config(ctx, args, suite),
         "positives": gated, "negatives": neg,
         "negatives_past_samples": neg_past, "survivors": survivors,
         "positives_failed": [l for l in gated if not m_o.passes_all(l)],
         "TPR": tpr, "TNR": (len(neg) - len(survivors)) / len(neg) if neg else None,
         "invalid_tests": sum(not c.valid for c in m_o.consensus), "n_tests": len(ours),
         "missing_after_retries": missing}
    judge_path(pid, suite).write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{pid}] judge {suite}: S+ {len(gated)}  S− {len(neg)} (qua mẫu {len(neg_past)})  "
          f"lọt {len(survivors)}  TNR {fmt(j['TNR'])}  TPR {fmt(tpr)}", flush=True)
    return j


def feedback_problem(pid: str, ctx: dict, j: dict, args) -> dict:
    """VÒNG FEEDBACK (chỉ cho bài có S− lọt vòng judge): sinh test mới, chấm, ghi riêng."""
    pdir = OUT / pid
    pool, problem, by_label = ctx["pool"], ctx["problem"], ctx["by_label"]
    kind, eps, ours = ctx["kind"], ctx["eps"], ctx["ours"]
    gated, neg, survivors = j["positives"], j["negatives"], j["survivors"]
    pos_ok = [l for l in gated if l not in j["positives_failed"]]    # S+ AC trên bộ ours gốc
    fb, hold = split_holdout(survivors, args.holdout_frac, pid)
    print(f"[{pid}] feedback: lọt {len(survivors)} → feedback {len(fb)}, giữ lại {len(hold)}",
          flush=True)
    validator = EVAL / "ours" / pid / "_validator.cpp"
    validator_code = validator.read_text(encoding="utf-8") if validator.exists() else ""

    constraints = {}
    if (cp := EVAL / "ours" / pid / "constraints.json").exists():
        constraints = json.loads(cp.read_text(encoding="utf-8"))
    guarantees = "\n".join(f"- {g}" for g in constraints.get("guarantees") or []) or "(see statement)"
    themes = ", ".join(sorted({t.meta.get("theme", "?") for t in ours}))

    set_usage_log(pdir / "_llm_usage.jsonl")
    new_tests: list[SuiteTest] = []          # test mới đã qua validator + có đồng thuận
    cells: dict[str, dict[str, str]] = {}     # tên test mới → {nhãn: ô kết quả}
    log: list[dict] = []
    tdir = pdir / "tests"
    for label in fb[:args.max_survivors]:
        wrong = by_label[label]
        messages = [{"role": "user", "content": PROMPT.format(
            tl=pool["time_limit_s"], statement=problem.description,
            guarantees=guarantees, oracle_lang=problem.oracle_lang,
            oracle_code=problem.oracle_code[:CODE_CAP], wrong_lang=wrong.language,
            wrong_code=wrong.code[:CODE_CAP], themes=themes, k=args.tests_per_survivor)}]
        entry = {"label": label, "rounds": [], "killed": False}
        for rnd in range(1, args.rounds + 1):
            try:
                reply, cand = ask_tests(messages)
            except Exception as e:
                entry["rounds"].append({"error": f"LLM {type(e).__name__}: {e}"[:300]})
                break
            cand = cand[:args.tests_per_survivor]
            inputs = materialize(cand)
            texts = [(i, x) for i, (x, err) in enumerate(inputs) if x is not None]
            problems_fb = [f"Test {i + 1}: {err}" for i, (x, err) in enumerate(inputs) if x is None]
            keep: list[tuple[int, str]] = []
            for i, x in texts:
                if why := sanity_check(x):
                    problems_fb.append(f"Test {i + 1}: {why}")
                else:
                    keep.append((i, x))
            if keep:
                verdicts = validate_inputs(validator_code, [x for _, x in keep])
                kept2 = []
                for (i, x), (good, msg) in zip(keep, verdicts):
                    if good:
                        kept2.append((i, x))
                    else:
                        problems_fb.append(f"Test {i + 1}: rejected by validator: {msg[:300]}")
                keep = kept2
            # ghi test hợp lệ ra đĩa rồi chấm toàn pool trên chúng
            fresh: list[SuiteTest] = []
            for i, x in keep:
                d = tdir / f"{i + 1:02d}_{label}_r{rnd}"
                d.mkdir(parents=True, exist_ok=True)
                p = d / "input_000.txt"
                p.write_text(x, encoding="utf-8", newline="")
                fresh.append(SuiteTest(p.relative_to(pdir).as_posix(), str(p),
                                       {"theme": "feedback", "target": label}))
            killed_here = False
            if fresh:
                r_f = run_cached(pid, f"fb_{label}_r{rnd}", fresh,
                              [by_label[l] for l in gated + survivors], pool, args)
                labels_f = [l for l in gated + survivors if l in r_f and not r_f[l].get("error")]
                m_f = build_matrix("fb", [t.name for t in fresh], results_of(r_f, labels_f),
                                   set(gated), kind, eps, args.min_support)
                # Giữ test chỉ khi ĐỒNG THỜI: (1) mọi S+ đã qua bộ ours gốc vẫn AC trên nó,
                # (2) nó làm ít nhất một S− lọt trượt. Test bị loại đổi tên "_rejected_…".
                accepted = 0
                for jx, (t, c) in enumerate(zip(fresh, m_f.consensus)):
                    row = {l: r[jx] for l, r in m_f.rows.items()}
                    bad_pos = [l for l in pos_ok if row.get(l, PASS) != PASS]
                    kills = [l for l in survivors if row.get(l, PASS) not in (PASS, "-")]
                    test_no = int(t.name.split("/")[1].split("_")[0])
                    if not c.valid:
                        why = ("correct solutions disagree on its answer — it is probably invalid")
                    elif bad_pos:
                        codes = sorted({row[l] for l in bad_pos})
                        why = (f"{len(bad_pos)} CORRECT solutions fail it (verdicts {codes}; "
                               "T = time limit) — every correct solution must still pass")
                    elif not kills:
                        why = "every correct AND every wrong solution passes it — it catches nothing"
                    else:
                        why = ""
                    if why:
                        problems_fb.append(f"Test {test_no}: rejected — {why}.")
                        d = Path(t.input_path).parent
                        d.rename(d.with_name("_rejected_" + d.name))
                        continue
                    accepted += 1
                    new_tests.append(t)
                    cells[t.name] = row
                    if label in kills:
                        killed_here = True
            else:
                accepted = 0
            entry["rounds"].append({"proposed": len(cand), "valid": len(fresh), "accepted": accepted,
                                    "killed": killed_here, "issues": problems_fb[:10]})
            print(f"  [{label}] vòng {rnd}: đề xuất {len(cand)}, qua validator {len(fresh)}, "
                  f"giữ {accepted}, {'GIẾT ĐƯỢC' if killed_here else 'chưa giết'}", flush=True)
            if killed_here:
                entry["killed"] = True
                break
            fb_text = ("None of your tests made the wrong solution fail: on every valid test its "
                       "output matched the correct answer (and it ran within the time limit).")
            if problems_fb:
                fb_text += "\nProblems with your tests:\n" + "\n".join(problems_fb[:10])
            fb_text += "\nRe-examine the bug and propose different tests in the same format."
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": fb_text}]
        log.append(entry)
    set_usage_log(None)

    # Bộ sau = ours + mọi test mới có đồng thuận: một bài nộp trượt nếu trượt ≥1 test mới.
    def killed_by_new(l: str) -> bool:
        return any(c.get(l, PASS) not in (PASS, "-") for c in cells.values())

    after_dead = {l for l in survivors if killed_by_new(l)}
    rejected_pos = [l for l in gated if killed_by_new(l)]     # S+ trượt test mới
    passed_after = [l for l in gated if l not in j["positives_failed"] and l not in rejected_pos]
    n_neg = len(neg)
    dead_before = n_neg - len(survivors)
    pdir.mkdir(parents=True, exist_ok=True)
    res = {
        "id": pid, "n_pos": len(gated), "n_neg": n_neg, "survivors": survivors,
        "feedback": fb, "holdout": hold, "new_tests": len(new_tests),
        "TNR_before": dead_before / n_neg if n_neg else None,
        "TNR_after": (dead_before + len(after_dead)) / n_neg if n_neg else None,
        "feedback_killed": sorted(after_dead & set(fb)),
        "holdout_killed": sorted(after_dead & set(hold)),
        "TPR_after": len(passed_after) / len(gated) if gated else None,
        "positives_rejected": rejected_pos, "log": log,
    }
    (pdir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{pid}] TNR {fmt(res['TNR_before'])} → {fmt(res['TNR_after'])}  "
          f"(feedback giết {len(res['feedback_killed'])}/{len(fb)}, "
          f"giữ lại giết {len(res['holdout_killed'])}/{len(hold)}, test mới {len(new_tests)})", flush=True)
    return res


def fmt(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


# --------------------------------------------------------------------------- #
# Báo cáo
# --------------------------------------------------------------------------- #

def write_report(judged: list[dict], fed: dict[str, dict]) -> None:
    """`judged`: kết quả vòng judge mọi bài; `fed`: kết quả vòng feedback (bài có S− lọt)."""
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    rows = []
    for jd in judged:
        f = fed.get(jd["id"])
        rows.append({"id": jd["id"], "n_neg": len(jd["negatives"]), "lot": len(jd["survivors"]),
                     "tnr0": jd["TNR"], "tpr0": jd["TPR"],
                     "tnr1": f["TNR_after"] if f else jd["TNR"],
                     "tpr1": f["TPR_after"] if f and f["TPR_after"] is not None else jd["TPR"],
                     "fb": f"{len(f['feedback_killed'])}/{len(f['feedback'])}" if f else "-",
                     "ho": f"{len(f['holdout_killed'])}/{len(f['holdout'])}" if f else "-",
                     "new": f["new_tests"] if f else 0})
    fs = list(fed.values())
    L = ["# Vòng judge + vòng feedback (bài tập trên lớp — không thuộc paper)", "",
         f"Vòng judge: {len(judged)} bài, bộ `ours` gốc trên pool lớn. Vòng feedback: chỉ "
         f"{len(fs)} bài có S− lọt vòng judge. TNR/TPR macro theo bài; bài không qua vòng "
         "feedback giữ nguyên số của vòng judge.", "",
         "| chỉ số | sau vòng judge | sau vòng feedback |", "|---|---|---|",
         f"| TNR (macro) | {fmt(mean(r['tnr0'] for r in rows))} | {fmt(mean(r['tnr1'] for r in rows))} |",
         f"| TPR (macro) | {fmt(mean(r['tpr0'] for r in rows))} | {fmt(mean(r['tpr1'] for r in rows))} |",
         f"| S− lọt | {sum(r['lot'] for r in rows)} | "
         f"{sum(r['lot'] for r in rows) - sum(len(f['feedback_killed']) + len(f['holdout_killed']) for f in fs)} |",
         "", f"Vòng feedback: nhóm feedback bị giết "
         f"{sum(len(f['feedback_killed']) for f in fs)}/{sum(len(f['feedback']) for f in fs)}, "
         f"nhóm giữ lại (không đưa cho LLM) bị giết "
         f"{sum(len(f['holdout_killed']) for f in fs)}/{sum(len(f['holdout']) for f in fs)}, "
         f"{sum(f['new_tests'] for f in fs)} test mới. Nhóm feedback được đưa thẳng mã nguồn "
         "cho LLM nên tỉ lệ của nó lạc quan; nhóm giữ lại mới cho biết test mới có bắt được "
         "lỗi CHƯA thấy hay không.", "",
         "| bài | S− | lọt judge | TNR judge | TNR feedback | TPR judge | TPR feedback | "
         "feedback giết | giữ lại giết | test mới |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['id']} | {r['n_neg']} | {r['lot']} | {fmt(r['tnr0'])} | {fmt(r['tnr1'])} | "
                 f"{fmt(r['tpr0'])} | {fmt(r['tpr1'])} | {r['fb']} | {r['ho']} | {r['new']} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT / 'report.md'}")


def write_compare(ids: list[str], others: list[str], load_judge,
                  mine: list[str] = ("ours",)) -> None:
    """
    So từng bộ của ta (`ours`, các bộ --gen-suites) với từng baseline TRÊN CÙNG pool lớn,
    cùng cách tính, chỉ trên các bài cả hai bộ đã chấm xong. Kết quả vòng judge không
    thuộc feedback → ghi chung eval/.
    """
    from pipelines.consensus import paired_bootstrap
    L = ["# So sánh vòng judge trên pool lớn (150 S+ / 150 S−)", "",
         "Cùng pool, cùng máy chấm, cùng ngưỡng đồng thuận 75%; TPR thô (chưa lọc S+ gán "
         "nhãn sai), TNR tính cả S− trượt test mẫu. Macro theo bài; hiệu = bộ ta − baseline, "
         "CI 95% bootstrap ghép cặp.", ""]
    for me, b in [(me, b) for me in mine for b in others]:
        pairs = [(o, x) for pid in ids if (o := load_judge(pid, me)) and (x := load_judge(pid, b))]
        L += [f"## {me} vs {b} — {len(pairs)} bài", ""]
        if not pairs:
            L += ["(chưa có bài nào chấm xong cả hai bộ)", ""]
            continue
        L += [f"| chỉ số | {me} | {b} | hiệu | CI 95% | p |", "|---|---|---|---|---|---|"]
        for m in ("TPR", "TNR"):
            a = [o[m] for o, x in pairs if o[m] is not None and x[m] is not None]
            c = [x[m] for o, x in pairs if o[m] is not None and x[m] is not None]
            d = paired_bootstrap(a, c)
            L.append(f"| {m} | {fmt(sum(a) / len(a))} | {fmt(sum(c) / len(c))} | "
                     f"{d['mean_diff'] * 100:+.2f} | [{d['ci95'][0] * 100:+.2f}, {d['ci95'][1] * 100:+.2f}] | "
                     f"{d['p_two_sided']:.4f} |")
        inv_o = sum(o["invalid_tests"] for o, _ in pairs); n_o = sum(o["n_tests"] for o, _ in pairs)
        inv_x = sum(x["invalid_tests"] for _, x in pairs); n_x = sum(x["n_tests"] for _, x in pairs)
        L += ["", f"Test không hợp lệ: {me} {inv_o}/{n_o}, {b} {inv_x}/{n_x}. Số test TB/bài: "
                  f"{me} {n_o / len(pairs):.0f}, {b} {n_x / len(pairs):.0f}. "
                  f"S− lọt: {me} {sum(len(o['survivors']) for o, _ in pairs)}, "
                  f"{b} {sum(len(x['survivors']) for _, x in pairs)}.", "",
              f"| bài | TPR {me} | TPR {b} | TNR {me} | TNR {b} |", "|---|---|---|---|---|"]
        L += [f"| {o['id']} | {fmt(o['TPR'])} | {fmt(x['TPR'])} | {fmt(o['TNR'])} | {fmt(x['TNR'])} |"
              for o, x in pairs]
        L.append("")
    path = EVAL / "judge_bigpool_compare.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Đã ghi {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vòng judge (bộ ours gốc, pool lớn) rồi vòng feedback "
                                             "(sinh thêm test cho S− lọt)")
    ap.add_argument("--phase", choices=("all", "judge", "feedback"), default="all",
                    help="all = judge XONG mọi bài rồi mới feedback các bài có S− lọt")
    ap.add_argument("--ids", default="", help="mặc định: mọi bài đã sinh xong trong eval/ours")
    ap.add_argument("--dataset", default=str(ROOT))
    ap.add_argument("--max-per-family", type=int, default=1, help="như files_per_family của thực nghiệm")
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--k-pos", type=int, default=150,
                    help="số S+ của pool (0 cùng --k-neg 0 = dùng pool 12/20 của paper)")
    ap.add_argument("--k-neg", type=int, default=150, help="số S− của pool")
    ap.add_argument("--seed", type=int, default=2026, help="như build_pools.py")
    ap.add_argument("--holdout-frac", type=float, default=0.5,
                    help="tỉ lệ S− lọt giữ lại, không đưa cho LLM (0 = đưa hết)")
    ap.add_argument("--max-survivors", type=int, default=5, help="số S− feedback tối đa mỗi bài")
    ap.add_argument("--tests-per-survivor", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3, help="số lần hỏi lại LLM khi chưa giết được")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0,
                    help="chỉ lấy N bài sinh xong ĐẦU TIÊN; chưa đủ thì chờ pha sinh (0 = mọi bài hiện có)")
    ap.add_argument("--poll", type=int, default=600, help="giây giữa hai lần kiểm tra bài mới sinh xong")
    ap.add_argument("--suites", default="ours",
                    help="các bộ chấm ở vòng judge, vd. ours,codecontests_o (bộ khác lấy ở "
                         "eval/suites/<bộ>/); vòng feedback chỉ dùng ours")
    ap.add_argument("--min-free-gb", type=float, default=1.5,
                    help="commit trống tối thiểu (GB) trước khi chấm mỗi bộ; thấp hơn thì chờ")
    ap.add_argument("--gen-suites", default="",
                    help="bộ pipeline sinh với k khác, dạng tên:k (vd. x2:2,x3:3) — test ở "
                         "eval/<tên>/, cắt k tệp mỗi họ; tự thêm vào --suites")
    ap.add_argument("--redo", action="store_true", help="làm lại cả bài đã có kết quả")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    args.gen_suites = parse_gen_suites(args.gen_suites)
    args.suites = [x.strip() for x in args.suites.split(",") if x.strip()]
    if "ours" not in args.suites:
        args.suites.insert(0, "ours")
    args.suites += [n for n in args.gen_suites if n not in args.suites]

    def generated() -> list[str]:
        """Bài đã sinh xong, theo THỨ TỰ sinh xong (thời điểm ghi summary.json)."""
        done = [p for p in (EVAL / "ours").iterdir()
                if (p / "summary.json").exists() and (EVAL / "pools" / f"{p.name}.json").exists()]
        return [p.name for p in sorted(done, key=lambda p: (p / "summary.json").stat().st_mtime)]

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    else:
        ids = generated()
        if args.limit:
            ids = ids[:args.limit]

    def load_judge(pid: str, suite: str = "ours") -> dict | None:
        p = judge_path(pid, suite)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    if not args.report_only:
        from local_judge import container_ready
        ok, msg = container_ready()
        if not ok:
            sys.exit(f"Máy chấm cục bộ chưa sẵn sàng: {msg}")
        t0 = time.time()
        if args.phase in ("all", "judge"):
            target = args.limit or len(ids)
            print(f"##### VÒNG JUDGE: {target} bài" + (" (chờ pha sinh khi chưa đủ bài)"
                                                      if args.limit and not args.ids else ""), flush=True)
            seen: set[str] = set()
            fails: dict[str, int] = {}             # số lần chấm lỗi máy chấm của từng bài
            while True:
                retry = False
                for pid in ids:
                    if pid in seen:
                        continue
                    seen.add(pid)
                    try:
                        ctx = load_context(pid, args)
                        if ctx is None:
                            continue
                        for suite in args.suites:
                            wait_for_memory(args.min_free_gb)
                            if not ctx["suites"].get(suite):
                                continue               # bộ này không có test cho bài
                            old = load_judge(pid, suite)
                            if old and old.get("config") == judge_config(ctx, args, suite)                                     and not args.redo:
                                continue
                            print(f"=== judge {suite} [{len(seen)}/{target}] {pid}  "
                                  f"({time.time() - t0:.0f}s)", flush=True)
                            # Lỗi máy chấm lặp lại ≥3 lần → bỏ bài nộp thiếu kết quả (ghi vào
                            # missing_after_retries) thay vì chờ mãi.
                            judge_problem(pid, ctx, args, allow_missing=fails.get(pid, 0) >= 3,
                                          suite=suite)
                    except Exception as e:
                        print(f"[{pid}] LỖI judge {type(e).__name__}: {e}", flush=True)
                        fails[pid] = fails.get(pid, 0) + 1
                        seen.discard(pid)          # chấm lại ở lượt sau
                        retry = True
                # Chưa đủ `--limit` bài đã sinh xong, hoặc có bài lỗi → chờ rồi làm tiếp.
                if not retry and (args.ids or not args.limit or len(ids) >= args.limit):
                    break
                time.sleep(args.poll)
                ids = generated()[:args.limit]
        if args.phase in ("all", "feedback"):
            todo = [pid for pid in ids if (jd := load_judge(pid)) and jd["survivors"]
                    and (args.redo or not (OUT / pid / "result.json").exists())]
            print(f"##### VÒNG FEEDBACK: {len(todo)} bài có S− lọt vòng judge", flush=True)
            for n, pid in enumerate(todo, 1):
                try:
                    ctx = load_context(pid, args)
                    jd = load_judge(pid)
                    if ctx is None or jd.get("config") != judge_config(ctx, args):
                        print(f"[{pid}] bỏ: kết quả judge cũ không khớp cấu hình — chạy lại --phase judge")
                        continue
                    print(f"=== feedback [{n}/{len(todo)}] {pid}  ({time.time() - t0:.0f}s)", flush=True)
                    feedback_problem(pid, ctx, jd, args)
                except Exception as e:
                    print(f"[{pid}] LỖI feedback {type(e).__name__}: {e}", flush=True)

    judged = [jd for pid in ids if (jd := load_judge(pid))]
    fed = {pid: json.loads((OUT / pid / "result.json").read_text(encoding="utf-8"))
           for pid in ids if (OUT / pid / "result.json").exists()}
    if judged:
        write_report(judged, fed)
    mine = ["ours"] + list(args.gen_suites)
    others = [x for x in args.suites if x not in mine]
    if others:
        write_compare(ids, others, load_judge, mine)


if __name__ == "__main__":
    main()
