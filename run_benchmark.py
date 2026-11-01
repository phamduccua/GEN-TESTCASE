"""
Pipeline benchmark đầu-cuối.

    đata.xlsx  +  Code-Contests-Plus
          │
          ├─ (chỉ lấy các bài có mặt ở CẢ HAI nguồn)
          ▼
    với mỗi bài:  generate_judge(description, oracle)  →  bench_out/<ID>/
          │                                                   ├─ positive/…/input_*.txt
          │                                                   ├─ negative/…
          │                                                   └─ performance/…
          ▼
    chấm correct_submissions + incorrect_submissions trên bộ test đó
          ▼
    bench_out/<ID>/result.json   (TP/TN/FP/FN của từng bài)
    bench_out/results.json       (tổng hợp micro + macro)

Cách dùng:
    python run_benchmark.py                          # chạy toàn bộ, có resume
    python run_benchmark.py --limit 5                # thử nhanh 5 bài
    python run_benchmark.py --ids 1340_C,1362_C      # chạy đúng vài bài
    python run_benchmark.py --max-correct 20 --max-incorrect 40 --workers 12
    python run_benchmark.py --aggregate-only         # chỉ gộp lại kết quả đã có
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from main import generate_judge
from pipelines.analysis import extract_constraints
from pipelines.llm import infra_failures, set_usage_log, usage_summary
from pipelines.benchmark import (
    Testcase, UNMEASURABLE, aggregate, confusion, judge_pool,
    sample_gate, save_json, verify_oracle, set_extra_unmeasurable,
)
from pipelines.dataset import Problem, Submission, load_problems, load_problems_by_id

ROOT = Path(__file__).parent
# Chế độ cũ (oracle chọn tay trong xlsx) — tệp đã chuyển sang ../code_paper_archive.
DEFAULT_XLSX = ROOT.parent / "code_paper_archive" / "đata.xlsx"

# Console Windows mặc định là cp1252 → mọi dòng log tiếng Việt sẽ ném
# UnicodeEncodeError và giết cả lượt chạy. Ép UTF-8 ngay từ đầu.
for _stream in (sys.stdout, sys.stderr):
    if (_stream.encoding or "").lower().replace("-", "") != "utf8":
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

DEFAULT_DATASET = ROOT
DEFAULT_OUT = ROOT / "eval" / "ours"
# Số bài hỏng LIÊN TIẾP cùng một loại lỗi thì coi là lỗi hệ thống và dừng.
SYSTEMATIC_STREAK = 3


# --------------------------------------------------------------------------- #
# Lấy mẫu bài nộp
# --------------------------------------------------------------------------- #

def sample_submissions(subs: list[Submission], k: int, seed: int) -> list[Submission]:
    """
    Lấy mẫu phân tầng theo ngôn ngữ, tất định theo seed.

    Phân tầng là cần thiết: một bài có 238 lời giải C++ và 11 lời giải Python;
    lấy mẫu ngẫu nhiên thuần sẽ gần như không bao giờ chạm tới Python, che mất
    các lỗi chỉ xuất hiện ở ngôn ngữ chậm (đặc biệt là TLE).
    """
    if k <= 0 or len(subs) <= k:
        return list(subs)

    by_lang: dict[str, list[Submission]] = {}
    for s in subs:
        by_lang.setdefault(s.language.lower(), []).append(s)

    rng = random.Random(seed)
    for group in by_lang.values():
        rng.shuffle(group)

    picked: list[Submission] = []
    langs = sorted(by_lang)
    while len(picked) < k and any(by_lang[l] for l in langs):
        for l in langs:                       # round-robin qua các ngôn ngữ
            if by_lang[l] and len(picked) < k:
                picked.append(by_lang[l].pop())
    return picked


# --------------------------------------------------------------------------- #
# Thu thập test đã sinh
# --------------------------------------------------------------------------- #

def collect_tests(test_dir: Path, max_tests: int = 0,
                  max_per_family: int = 0) -> list[Testcase]:
    """
    Quét bench_out/<ID>/<chủ đề>/*/input_*.txt.

    Family có scale "small" (đọc từ _audit.json) không bị cắt theo max_per_family.

    `max_per_family > 0` giới hạn số tệp test lấy từ MỖI family (chọn lúc CHẤM,
    không phải lúc sinh). Sinh đủ 2 tệp/family một lần rồi chấm với 1 hay 2 tùy ý
    mà không phải sinh lại. `max_tests > 0` giới hạn TỔNG số test, lấy luân phiên
    qua các CHỦ ĐỀ thay vì cắt đuôi — cắt đuôi sẽ vứt sạch chủ đề cuối bảng chữ cái.
    """
    # Thư mục con giờ là CHỦ ĐỀ taxonomy (geometry/, boundary/, traps/, ...) chứ
    # không còn là ba nhãn cố định, nên phải quét mọi thư mục thay vì liệt kê tên.
    def _family_scale(family: Path) -> str:
        """scale của family đọc từ _audit.json (rỗng nếu không có)."""
        audit = family / "_audit.json"
        if not audit.exists():
            return ""
        try:
            spec = json.loads(audit.read_text(encoding="utf-8")).get("family_spec") or {}
        except (OSError, ValueError):
            return ""
        return str(spec.get("scale", ""))

    skip = {"_constraints"}
    buckets: dict[str, list[Testcase]] = {}
    for cat_dir in sorted(p for p in test_dir.iterdir()
                          if p.is_dir() and p.name not in skip and not p.name.startswith("_")):
        category = cat_dir.name
        found: list[Testcase] = []
        for family in sorted(cat_dir.iterdir()):
            if not family.is_dir():
                continue
            inputs = sorted(family.glob("input_*.txt"))
            if max_per_family > 0 and _family_scale(family) != "small":
                # Family `small` (chuỗi ngắn có cấu trúc) sinh nhiều tệp vài byte và
                # giá trị của nó nằm ở chính SỐ cấu trúc được phủ — cắt còn 1 tệp là
                # vứt bỏ gần hết. Đo trên 1109_B: 8 tệp của short_tiny_alphabet bắt
                # 32 lời giải sai. Chi phí chấm không đáng kể.
                inputs = inputs[:max_per_family]      # cắt per-family lúc chấm
            for inp in inputs:
                out = family / inp.name.replace("input_", "output_")
                if not out.exists():
                    continue
                found.append(Testcase(
                    name=f"{category}/{family.name}/{inp.name}",
                    input=inp.read_text(encoding="utf-8", errors="replace"),
                    expected=out.read_text(encoding="utf-8", errors="replace"),
                    input_path=str(inp),
                    expected_path=str(out),
                ))
        if found:
            buckets[category] = found

    all_tests = [t for c in sorted(buckets) for t in buckets[c]]
    if max_tests <= 0 or len(all_tests) <= max_tests:
        return all_tests

    picked, order = [], sorted(buckets)
    idx = {c: 0 for c in order}
    while len(picked) < max_tests and any(idx[c] < len(buckets[c]) for c in order):
        for c in order:
            if idx[c] < len(buckets[c]) and len(picked) < max_tests:
                picked.append(buckets[c][idx[c]])
                idx[c] += 1
    return picked


# --------------------------------------------------------------------------- #
# Tiền kiểm oracle
# --------------------------------------------------------------------------- #

def cached_constraints(problem: Problem, out_root: Path) -> dict:
    """
    Trích ràng buộc + test mẫu, có nhớ đệm ngoài thư mục test.

    Cache nằm ở bench_out/_constraints/<ID>.json chứ không nằm trong
    bench_out/<ID>/ vì thư mục đó bị xoá sạch mỗi lượt sinh lại test. Nhờ vậy
    lượt tiền kiểm `--verify-oracles-only` và lượt chạy đầy đủ dùng chung một
    lời gọi LLM thay vì gọi hai lần.
    """
    cache = out_root / "_constraints" / f"{problem.id}.json"
    if cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            # KHÔNG tái dùng kết quả hỏng. Một lần 429 của OpenAI mà bị ghi vào
            # cache sẽ khiến bài đó vĩnh viễn mang trạng thái no_sample ở mọi lượt
            # chạy sau, và ta lại tưởng là đề không có test mẫu.
            if not cached.get("_error"):
                return cached
        except json.JSONDecodeError:
            pass

    constraints = extract_constraints(problem.description)
    if not constraints.get("_error"):
        save_json(constraints, cache)
    return constraints


def verify_oracles(problems: list[Problem], out_root: Path, workers: int) -> dict:
    """
    Quét oracle của toàn bộ tập bài mà KHÔNG sinh test.

    Chi phí ~1 lời gọi LLM + 1 lời gọi judge mỗi bài, so với ~11 lời gọi LLM và
    ~540 lời gọi judge của lượt đầy đủ. Chạy cái này trước để biết mẫu số thật
    của benchmark là bao nhiêu bài.
    """
    def _check(p: Problem) -> dict:
        c = cached_constraints(p, out_root)
        res = verify_oracle(p, (c.get("sample_inputs") or [""])[0],
                            (c.get("sample_outputs") or [""])[0])
        return {"id": p.id, "checker_kind": p.checker_kind, **res}

    # Nút cổ chai ở đây là lời gọi LLM, không phải judge. Chạy 12 luồng cùng lúc
    # vào OpenAI chỉ tổ ăn 429 hàng loạt, nên hạ trần riêng cho pha này.
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as ex:
        rows = list(ex.map(_check, problems))

    by_status: dict[str, int] = {}
    for r in rows:
        # Tách `mismatch` thành hai nhóm: bài nhiều đáp án (oracle có thể vẫn
        # đúng, ta chỉ không chấm được) và oracle nghi sai thật. Gộp lại sẽ khiến
        # người đọc tưởng 30 bài có dữ liệu hỏng trong khi phần lớn là special judge.
        key = r["status"]
        if key == "mismatch":
            key = f"mismatch/{r.get('likely_cause', '?')}"
        by_status[key] = by_status.get(key, 0) + 1

    return {
        "total": len(rows),
        "by_status": by_status,
        "usable_ids": sorted(r["id"] for r in rows if r["status"] == "ok"),
        "oracle_suspect_ids": sorted(r["id"] for r in rows
                                     if r.get("likely_cause") == "oracle_suspect"),
        "problems": rows,
    }


# --------------------------------------------------------------------------- #
# Chạy một bài
# --------------------------------------------------------------------------- #

def _split_incorrect(problem: Problem, args) -> tuple[list, list]:
    """
    Tách tập bài nộp SAI thành (dev, heldout) một cách TẤT ĐỊNH theo seed.

    Cùng seed cho ra cùng phép tách ở mọi lúc, nên phase sinh và phase chấm — dù
    chạy cách nhau hàng giờ, thậm chí ở tiến trình khác — vẫn thống nhất tập
    heldout. Đây là điều kiện để tách hai phase mà không rò dev vào ma trận chấm.
    """
    rng = random.Random(args.seed)
    shuffled = list(problem.incorrect)
    rng.shuffle(shuffled)
    dev_fraction = args.dev_fraction if args.eval_during_generation else 0.0
    n_dev = int(len(shuffled) * dev_fraction)
    dev_subs = sample_submissions(shuffled[:n_dev], args.max_dev, args.seed)
    heldout = shuffled[n_dev:]
    return dev_subs, heldout


def run_problem_generate(problem: Problem, out_root: Path, args) -> dict:
    """
    PHA SINH: chỉ sinh test cho một bài, KHÔNG chấm.

    Trả về record với status:
      - "generated"           sinh xong, sẵn sàng để chấm (pha sau / run_problem_judge)
      - "skipped_special_judge" / "oracle_unverified" / "generation_failed"
        → trạng thái kết thúc, không nên chấm.
    """
    test_dir = out_root / problem.id                 # ← thư mục test = ID bài
    record: dict = {
        "id": problem.id,
        "title": problem.title,
        "status": "generated",
        "checker_kind": problem.checker_kind,
        "time_limit_ms": problem.time_limit_ms,
        "test_dir": str(test_dir),
    }

    if problem.checker_kind == "special" and args.skip_special:
        record["status"] = "skipped_special_judge"
        record["note"] = ("bài dùng special judge — nhiều đáp án hợp lệ, "
                          "so khớp chuỗi với oracle sẽ sinh FP giả")
        return record

    # Chạy lại một bài thì phải xoá sạch test cũ trước: tên thư mục family do LLM
    # đặt nên mỗi lượt sinh ra tên khác nhau, không xoá thì collect_tests sẽ gộp
    # test của nhiều lượt và kết quả không còn tái lập được.
    if test_dir.exists():
        shutil.rmtree(test_dir, ignore_errors=True)

    # ---- Cổng 0: oracle của tác giả có tái lập được đáp án mẫu không? ----
    # Chạy TRƯỚC khi sinh test: oracle hỏng thì mọi expected_output đều sai, và
    # một bài tốn ~11 lời gọi LLM nên phát hiện sớm là tiết kiệm thật.
    constraints = cached_constraints(problem, out_root)
    test_dir.mkdir(parents=True, exist_ok=True)
    save_json(constraints, test_dir / "constraints.json")
    # Ghi token MỌI lời gọi LLM của bài này (trích ràng buộc ở trên có thể đã lấy từ
    # cache — đúng, vì cache dùng chung giữa các lượt nên không tốn thêm).
    set_usage_log(test_dir / "_llm_usage.jsonl")

    s_in = (constraints.get("sample_inputs") or [""])[0]
    s_out = (constraints.get("sample_outputs") or [""])[0]
    if getattr(args, "manifest", ""):
        # Oracle đã được build_pools kiểm trên test mẫu tách TẤT ĐỊNH từ đề. Kiểm lại
        # bằng test mẫu do LLM trích ở đây sẽ loại oan bài khi LLM trích sai (1003_A),
        # và bài bị loại không để lại dấu → biến mất khỏi đánh giá của ours.
        record["oracle_check"] = {"status": "ok", "note": "đã kiểm ở build_pools.py"}
    else:
        record["oracle_check"] = verify_oracle(problem, s_in, s_out)
    if record["oracle_check"]["status"] in ("mismatch", "error"):
        record["status"] = "oracle_unverified"
        return record

    dev_subs, heldout = _split_incorrect(problem, args)
    dev_fraction = args.dev_fraction if args.eval_during_generation else 0.0
    record["split"] = {
        "dev_fraction_effective": dev_fraction,
        "dev_used": len(dev_subs),
        "heldout_available": len(heldout),
        "note": ("dev chỉ dùng làm phản hồi lúc sinh test; ma trận chấm trên heldout"
                 if dev_fraction else
                 "chế độ hai pha: không tách dev, toàn bộ lời giải sai dùng để chấm"),
    }

    solver_pool = [
        {"code": s.judge_code, "language_id": s.language_id, "label": s.label}
        for s in dev_subs if s.language_id is not None
    ] if dev_fraction > 0 else []

    # ---- Sinh test ----
    try:
        summary = generate_judge(
            problem_statement=problem.description,
            oracle_code=problem.oracle_code,
            language_id=problem.oracle_language_id,
            out_dir=str(test_dir),
            max_per_category=args.max_per_category or None,
            verbose=args.verbose,
            constraints=constraints,
            solver_pool=solver_pool,
            use_taxonomy=args.use_taxonomy,
            min_priority=args.min_priority,
            files_per_family=args.files_per_family,
            eval_during_generation=args.eval_during_generation,
        )
        record["generation"] = {
            "taxonomy": summary.get("taxonomy"),
            "total_saved": summary.get("total_saved", 0),
            "test_plan_summary": summary.get("test_plan_summary", {}),
            "complexity": (summary.get("capability", {})
                           .get("complexity_expectations", {}).get("expected")),
        }
    except MemoryError:
        # Lỗi TÀI NGUYÊN của máy: không đánh dấu, xoá thư mục → lượt sau sinh lại.
        set_usage_log(None)
        shutil.rmtree(test_dir, ignore_errors=True)
        record["status"] = "resource_error"
        record["error"] = "MemoryError — sẽ sinh lại ở lượt chạy sau"
        return record
    except Exception as e:
        if fails := infra_failures():
            return _llm_unavailable(record, test_dir, fails)
        record["status"] = "generation_failed"
        record["error"] = f"{type(e).__name__}: {e}"[:500]
        record["traceback"] = traceback.format_exc()[-2000:]
        record["llm_usage"] = usage_summary(test_dir / "_llm_usage.jsonl")
        set_usage_log(None)
        # Vẫn ghi dấu: lượt chạy lại không đốt LLM vào bài đã hỏng. Đánh giá đồng
        # thuận tính bài này là bộ test RỖNG (không bỏ bài — bỏ là ưu ái phương pháp).
        save_json(record, test_dir / "_generation.json")
        return record

    if fails := infra_failures():
        return _llm_unavailable(record, test_dir, fails)
    record["llm_usage"] = usage_summary(test_dir / "_llm_usage.jsonl")
    set_usage_log(None)
    # Đánh dấu đã sinh xong ra đĩa để pha chấm độc lập biết mà xử lý.
    save_json(record, test_dir / "_generation.json")
    return record


def _llm_unavailable(record: dict, test_dir: Path, fails: list[str]) -> dict:
    """
    Lỗi HẠ TẦNG LLM trong lúc sinh bài này → KHÔNG ghi dấu, xoá thư mục: bài sẽ
    được sinh lại từ đầu ở lượt sau. Ghi dấu ở đây sẽ biến lỗi hạ tầng thành "phương
    pháp thất bại" (bộ test rỗng) trong đánh giá.
    """
    set_usage_log(None)
    shutil.rmtree(test_dir, ignore_errors=True)
    record["status"] = "llm_unavailable"
    record["error"] = fails[0]
    record["n_infra_failures"] = len(fails)
    return record


def load_judged_labels(test_dir: Path, only_failed: bool = False) -> set[str]:
    """
    Đọc nhãn các bài nộp đã chấm ở lượt trước từ verdicts.json.

    `only_failed=True` chỉ lấy những bài KHÔNG đo được (Submission Error, System
    Error, ...) — tức các bài hỏng vì máy chấm chứ không phải vì lời giải. Dùng để
    chấm lại riêng phần hỏng thay vì chạy lại cả trăm bài nộp.
    """
    vpath = test_dir / "verdicts.json"
    if not vpath.exists():
        return set()
    rows = json.loads(vpath.read_text(encoding="utf-8"))
    if not only_failed:
        return {r["label"] for r in rows if r.get("label")}
    return {r["label"] for r in rows
            if r.get("label")
            and any(str(r.get("status", "")).startswith(s) for s in UNMEASURABLE)}


def run_problem_judge(problem: Problem, out_root: Path, args,
                      record: dict | None = None,
                      only_labels: set[str] | None = None) -> dict:
    """
    PHA CHẤM: chấm hai tập bài nộp trên bộ test ĐÃ SINH trong bench_out/<ID>/.

    Không sinh lại, không xoá thư mục. Dùng được độc lập (judge_one.py hoặc
    --phase judge): tự nạp constraints + capability từ đĩa và dựng lại phép tách
    heldout tất định. `record` truyền vào khi ghép nối trong run_problem để khỏi
    kiểm oracle hai lần.

    `only_labels` — chấm ĐÚNG các bài nộp mang những nhãn này thay vì lấy mẫu lại
    (xem load_judged_labels). Dùng để chạy lại chính xác tập đã test lần trước.
    """
    started = time.time()
    test_dir = out_root / problem.id

    if record is None:
        # Chạy độc lập: phải có dấu vết sinh test trước đó.
        if not test_dir.exists():
            return {"id": problem.id, "status": "not_generated",
                    "note": f"chưa có {test_dir} — chạy pha sinh trước"}
        record = {
            "id": problem.id, "title": problem.title, "status": "generated",
            "checker_kind": problem.checker_kind,
            "time_limit_ms": problem.time_limit_ms, "test_dir": str(test_dir),
        }

    # Trạng thái kết thúc từ pha sinh (oracle hỏng, sinh lỗi, bỏ qua) → không chấm.
    if record.get("status") not in ("generated", "ok"):
        return record

    # constraints: ưu tiên bản đã lưu cạnh test, lùi về cache/LLM nếu thiếu.
    cpath = test_dir / "constraints.json"
    if cpath.exists():
        constraints = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        constraints = cached_constraints(problem, out_root)
    s_in = (constraints.get("sample_inputs") or [""])[0]
    s_out = (constraints.get("sample_outputs") or [""])[0]
    record.setdefault("oracle_check", verify_oracle(problem, s_in, s_out))

    _, heldout = _split_incorrect(problem, args)

    # Số test dùng MỖI family chọn ở đây, lúc CHẤM: sinh đủ một lần rồi chấm với
    # 1 hay 2 tùy ý. --files-per-family đóng cả hai vai — lúc sinh là số tệp TẠO
    # RA, lúc chấm là số tệp DÙNG (cắt ở collect_tests).
    tests = collect_tests(test_dir, args.max_tests,
                          max_per_family=getattr(args, "files_per_family", 0))
    record["n_tests"] = len(tests)
    if not tests:
        record["status"] = "no_tests_generated"
        return record

    # capability để dựng trivial solver — nạp từ đĩa (không còn `summary` trong RAM).
    cappath = test_dir / "capability.json"
    capability = (json.loads(cappath.read_text(encoding="utf-8"))
                  if cappath.exists() else {})

    # ---- Chấm ----
    if only_labels is not None:
        # CHẠY LẠI ĐÚNG các bài nộp đã chấm lần trước, lấy theo NHÃN chứ không lấy
        # mẫu lại. Cần thiết khi lượt trước hỏng vì máy chấm (Submission Error /
        # System Error): muốn so sánh trước-sau thì phải đúng cùng tập bài nộp,
        # mà lấy mẫu lại có thể ra tập khác nếu max_correct/seed đổi.
        correct = [s for s in problem.correct if s.label in only_labels]
        incorrect = [s for s in problem.incorrect if s.label in only_labels]
        record["rerun"] = {
            "requested": len(only_labels),
            "matched": len(correct) + len(incorrect),
            "missing": sorted(only_labels - {s.label for s in correct + incorrect}),
        }
    else:
        correct = sample_submissions(problem.correct, args.max_correct, args.seed)
        # CHỈ lấy từ phần held-out: các bài nộp đã dùng làm phản hồi lúc sinh test
        # không bao giờ được xuất hiện trong ma trận nhầm lẫn.
        incorrect = sample_submissions(heldout, args.max_incorrect, args.seed)
    record["sampled"] = {"correct": len(correct), "incorrect": len(incorrect),
                         "available": {"correct": len(problem.correct),
                                       "incorrect": len(problem.incorrect)}}
    if not correct and not incorrect:
        record["status"] = "no_submissions"
        return record

    # ---- Cổng lọc bằng test mẫu: loại các bài nộp mà môi trường của ta không
    #      tái lập được, trước khi chúng biến thành FP oan ----
    gate: dict[str, bool] = {}
    env_broken: list[str] = []
    if not args.no_sample_gate and s_in.strip() and s_out.strip():
        gate = sample_gate(correct + incorrect, s_in, s_out, problem, args.workers)
        env_broken = [s.label for s in correct if gate.get(s.label) is False]
        correct = [s for s in correct if gate.get(s.label) is not False]
    record["sample_gate"] = {
        "applied": bool(gate),
        "excluded_correct": env_broken,
        "note": "bài nộp đúng nhưng trượt test mẫu của đề → lỗi môi trường, loại khỏi ma trận",
    }

    # ---- PHA 2: chấm TRỌN BỘ test đã sinh ----
    # Bộ giải in hằng số được đưa vào đây thay vì chấm xen kẽ lúc sinh. Chúng
    # phải bị TOÀN BỘ bộ test loại; nếu sống sót thì một lời giải chỉ in một
    # đáp án cố định cũng AC được.
    from main import build_trivial_solvers
    trivial = [
        Submission(code=t["code"], language="py3", label=t["label"], is_correct=False)
        for t in build_trivial_solvers(capability)
    ]

    print(f"  chấm {len(correct)} đúng + {len(incorrect)} sai trên {len(tests)} test")
    verdicts = (judge_pool(correct, tests, problem, args.workers,
                           args.use_checker_hints, progress="lời giải ĐÚNG")
                + judge_pool(incorrect, tests, problem, args.workers,
                             args.use_checker_hints, progress="lời giải SAI"))

    if trivial:
        tv = judge_pool(trivial, tests, problem, args.workers, args.use_checker_hints,
                        progress="bộ giải tầm thường")
        survivors = [v.label for v in tv if v.accepted]
        record["trivial_killing"] = {
            "tested": [t.label for t in trivial],
            "survivors": survivors,
            "all_killed": not survivors,
            "note": "bộ giải in hằng số sống sót nghĩa là bộ test không phân biệt được đáp án",
        }

    record["confusion"] = confusion(verdicts)

    # Bộ test ta sinh ra có hơn gì các test mẫu vốn đã in sẵn trong đề?
    # TP nào mà test mẫu cũng đã bắt được thì generator không lập công.
    if gate:
        # Lời giải SAI bị bộ test bắt = TP theo quy ước của pipeline này.
        tp_labels = {v.label for v in verdicts if v.cell == "TP"}
        by_sample = {l for l in tp_labels if gate.get(l) is False}
        record["confusion"]["TP_caught_by_sample"] = len(by_sample)
        record["confusion"]["TP_beyond_sample"] = len(tp_labels) - len(by_sample)
    # FP là dấu hiệu generator sinh input sai đặc tả — giữ lại để truy vết
    # Báo động giả = lời giải ĐÚNG bị loại oan = FP. Đây là dấu hiệu generator
    # sinh input sai đặc tả, nên giữ lại kèm test đã gây ra để truy vết.
    record["false_alarms"] = [
        {"label": v.label, "status": v.status, "failed_on": v.failed_on}
        for v in verdicts if v.cell == "FP"
    ]
    # Lọt lỗi = lời giải SAI vẫn được AC = FN.
    record["missed"] = [v.label for v in verdicts if v.cell == "FN"]
    record["excluded"] = [
        {"label": v.label, "status": v.status}
        for v in verdicts if v.cell == "EXCLUDED"
    ]
    record["elapsed_s"] = round(time.time() - started, 1)
    record["status"] = "ok"          # sinh khởi tạo "generated"; chấm xong → "ok"

    save_json([asdict(v) for v in verdicts], test_dir / "verdicts.json")
    save_json(record, test_dir / "result.json")
    return record


def run_problem(problem: Problem, out_root: Path, args) -> dict:
    """
    Sinh test cho một bài RỒI chấm ngay trên đó (hành vi mặc định, --phase all).

    Ghép hai pha: một bài sinh xong là chấm luôn, rồi mới sang bài sau. Muốn tách
    "sinh hết mọi bài trước, chấm sau" thì chạy --phase generate rồi --phase judge.
    """
    rec = run_problem_generate(problem, out_root, args)
    if rec.get("status") != "generated":     # oracle hỏng / sinh lỗi / bỏ qua
        return rec
    return run_problem_judge(problem, out_root, args, rec)


# --------------------------------------------------------------------------- #
# Điều phối
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark bộ sinh testcase trên Code-Contests-Plus")
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--ids", default="", help="danh sách id cách nhau bởi dấu phẩy")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N bài đầu")
    ap.add_argument("--max-correct", type=int, default=20)
    ap.add_argument("--max-incorrect", type=int, default=40)
    # Mặc định dùng HẾT test đã sinh. Trần 20 trước đây âm thầm vứt bỏ phần lớn
    # bộ test: đo trên 1017_E, cắt còn 8/30 tệp làm mất 2 lỗi (recall 0.53 -> 0.42).
    ap.add_argument("--max-tests", type=int, default=0,
                    help="số tệp test dùng để chấm (0 = dùng hết, mặc định)")
    ap.add_argument("--dev-fraction", type=float, default=0.3,
                    help="tỷ lệ bài nộp sai dành làm phản hồi lúc sinh test "
                         "(0 = tắt vòng phản hồi). Phần còn lại là held-out để chấm.")
    ap.add_argument("--max-dev", type=int, default=8,
                    help="số bộ giải tối đa đưa vào pool phản hồi — mỗi cái tốn "
                         "judge call cho MỖI family nên giữ nhỏ")
    ap.add_argument("--max-per-category", type=int, default=0, help="0 = không giới hạn")
    ap.add_argument("--no-taxonomy", dest="use_taxonomy", action="store_false", default=True,
                    help="dùng planning tự do thay vì chọn từ taxonomy 19 chủ đề")
    ap.add_argument("--eval-during-generation", action="store_true", default=False,
                    help="chấm xen kẽ từng family ngay khi sinh (bật vòng phản hồi "
                         "đóng góp biên). Mặc định TẮT: sinh hết một lượt rồi mới chấm "
                         "trọn bộ test ở pha sau")
    ap.add_argument("--files-per-family", type=int, default=2,
                    help="số tệp test MỖI family (mặc định 2). Lúc SINH: số tệp tạo "
                         "ra (núm chi phí lớn nhất — mỗi tệp 1 lời gọi oracle). Lúc "
                         "CHẤM: số tệp DÙNG (cắt bớt), nên có thể sinh 2 rồi chấm với "
                         "1 mà không sinh lại. Đặt 1 nếu chỉ muốn 1 test/trường hợp")
    ap.add_argument("--min-priority", choices=("high", "medium", "low"), default="medium",
                    help="mức ưu tiên tối thiểu của trường hợp trong taxonomy (mặc định medium)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    # Mặc định KHÔNG đụng tới checker của tác giả: máy chấm chỉ so đầu ra bài nộp
    # với expected_output do oracle sinh ra. Hai cờ dưới đây chỉ để phân tích thêm.
    ap.add_argument("--skip-special", action="store_true", default=False,
                    help="bỏ qua bài mà checker gốc là special judge (mặc định TẮT — chấm hết)")
    ap.add_argument("--use-checker-hints", action="store_true", default=False,
                    help="dùng ngữ nghĩa checker gốc khi so sánh (mặc định TẮT — so khớp token)")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--no-sample-gate", action="store_true",
                    help="tắt cổng lọc test mẫu (giữ cả bài nộp môi trường không chạy được)")
    ap.add_argument("--verify-oracles-only", action="store_true",
                    help="chỉ kiểm chứng oracle trên test mẫu, không sinh test (rẻ)")
    ap.add_argument("--only-verified", action="store_true",
                    help="chỉ chạy các bài có oracle tái lập được đáp án mẫu; "
                         "tự tiền kiểm nếu chưa có bench_out/oracle_report.json")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="chỉ gộp lại các result.json đã có, không chạy gì thêm")
    ap.add_argument("--phase", choices=("all", "generate", "judge"), default="all",
                    help="all = sinh rồi chấm ngay từng bài (mặc định). "
                         "generate = CHỈ sinh test cho MỌI bài. "
                         "judge = CHỈ chấm trên test đã sinh sẵn. "
                         "Tách hai pha để sinh hết rồi mới chấm.")
    ap.add_argument("--exclude-nzec", action="store_true", default=False,
                    help="loại bài nộp ĐÚNG bị Runtime Error (NZEC) khỏi ma trận "
                         "(tính EXCLUDED thay vì FP). Bài nộp SAI bị RE vẫn tính TP "
                         "bình thường. Dùng để bỏ FP giả do test bẩn (Python/Java vỡ "
                         "vì lỗi định dạng) mà KHÔNG mất TP thật.")
    ap.add_argument("--manifest", default="",
                    help="eval/manifest.json (build_pools.py): lấy bài + oracle tự chọn từ đây "
                         "thay vì đata.xlsx. Dùng với --phase generate --out eval/ours; chấm "
                         "bằng run_consensus_eval.py")
    ap.add_argument("--results-file", default="results.json",
                    help="tên tệp tổng hợp trong --out (mỗi tiến trình sinh song song một tệp riêng)")
    ap.add_argument("--quiet", dest="verbose", action="store_false", default=True)
    args = ap.parse_args(argv)

    if args.manifest and args.eval_during_generation:
        # Pha sinh mà thấy lời giải của dataset là rò rỉ đúng kiểu CodeContests-O:
        # bộ test được tối ưu trên chính tập dùng để đánh giá.
        ap.error("--manifest không đi cùng --eval-during-generation (rò rỉ pool đánh giá)")

    # Áp cấu hình loại-trừ trước khi chấm bất kỳ bài nào.
    if args.exclude_nzec:
        set_extra_unmeasurable(("Runtime Error",))
        print("[cấu hình] Bài nộp ĐÚNG bị Runtime Error (NZEC) → EXCLUDED "
              "(--exclude-nzec). Bài SAI bị RE vẫn tính TP.")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    results_path = out_root / args.results_file

    only = [x for x in args.ids.split(",") if x.strip()] or None
    if args.manifest:
        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["problems"]
        if only:
            entries = [e for e in entries if e["id"] in set(only)]
        # Pha sinh không cần bài nộp: bỏ chúng để mỗi tiến trình khỏi giữ ~1.5 GB RAM.
        problems, missing = load_problems_by_id(
            args.dataset, [e["id"] for e in entries], {e["id"]: e["oracle"] for e in entries},
            with_submissions=args.phase != "generate")
    else:
        problems, missing = load_problems(args.xlsx, args.dataset, only_ids=only)

    # KHÔNG cắt theo --limit ở đây. Cắt trước khi lọc bài hỏng thì "--limit 5"
    # nghĩa là "lấy 5 bài rồi vứt bớt", và thực tế đã ra 2 bài dùng được: 1 thiếu
    # trong dataset, 2 oracle hỏng. --limit phải nghĩa là "5 bài CHẤM ĐƯỢC", nên
    # nó được áp dụng sau cổng lọc oracle bên dưới.
    print(f"Ghép được {len(problems)} bài từ {args.xlsx} × dataset")
    if missing:
        print(f"  Bỏ qua {len(missing)} id không có trong dataset: {missing}")

    if args.verify_oracles_only:
        report = verify_oracles(problems, out_root, args.workers)
        save_json(report, out_root / "oracle_report.json")
        print(f"\nKiểm chứng oracle trên test mẫu của đề: {report['by_status']}")
        for r in report["problems"]:
            if r["status"] != "ok":
                print(f"  {r['id']:10} {r['checker_kind']:8} "
                      f"{r.get('likely_cause') or r['status']:22}"
                      f"  {r.get('detail', r.get('note', ''))[:60]}")
        print(f"\n{len(report['usable_ids'])}/{report['total']} bài có oracle "
              f"tái lập được đáp án mẫu → đây là mẫu số thật của benchmark")
        if suspect := report.get("oracle_suspect_ids"):
            print(f"[!] {len(suspect)} bài NGHI ORACLE SAI THẬT (đề chỉ có một đáp án "
                  f"đúng): {suspect}")
            print("    Các bài mismatch còn lại là do đề chấp nhận nhiều đáp án — "
                  "oracle không sai.")
        print(f"Chi tiết: {out_root / 'oracle_report.json'}")
        return 0

    if args.only_verified:
        report_path = out_root / "oracle_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            print(f"Dùng lại {report_path.name}: {report['by_status']}")
        else:
            print("Chưa có oracle_report.json — chạy tiền kiểm trước...")
            report = verify_oracles(problems, out_root, args.workers)
            save_json(report, report_path)
            print(f"  {report['by_status']}")

        usable = set(report["usable_ids"])
        by_id = {r["id"]: r["status"] for r in report["problems"]}
        dropped: dict[str, list[str]] = {}
        for p in problems:
            if p.id not in usable:
                dropped.setdefault(by_id.get(p.id, "?"), []).append(p.id)
        problems = [p for p in problems if p.id in usable]

        total_dropped = sum(len(v) for v in dropped.values())
        print(f"Bỏ qua {total_dropped} bài:")
        for status, ids in sorted(dropped.items()):
            print(f"  {status:18} {len(ids):3}  {ids[:8]}{' ...' if len(ids) > 8 else ''}")
        if "no_sample" in dropped:
            print("  ^ no_sample = không trích được test mẫu nên KHÔNG kết luận được về "
                  "oracle. Kiểm tra bench_out/_constraints/<ID>.json trước khi coi là hỏng.")
        print(f"Còn {len(problems)} bài dùng được")

        # Bài dùng special judge có nhiều đáp án hợp lệ; oracle in ra một đáp án
        # khác đáp án mẫu là chuyện BÌNH THƯỜNG, nhưng ta chấm bằng so khớp chuỗi
        # nên nó sẽ chết ở cổng oracle ngay giữa lượt chạy và làm hụt số bài. Đã
        # yêu cầu "chỉ lấy bài đã kiểm chứng" thì loại chúng luôn từ đầu.
        n_special = sum(1 for p in problems if p.checker_kind == "special")
        if n_special:
            problems = [p for p in problems if p.checker_kind != "special"]
            print(f"  Bỏ thêm {n_special} bài special judge (nhiều đáp án hợp lệ — "
                  f"so khớp chuỗi sẽ sinh FP giả)")

    # --limit áp dụng SAU cùng: nó đếm số bài THỰC SỰ chấm được, không phải số
    # bài lấy ra rồi vứt bớt.
    if args.limit:
        problems = problems[:args.limit]
    print(f"→ {len(problems)} bài sẽ chạy\n")

    if args.phase != "all":
        print(f"\n*** PHA = {args.phase.upper()} — "
              + ("chỉ SINH test cho mọi bài, chưa chấm"
                 if args.phase == "generate"
                 else "chỉ CHẤM trên test đã sinh sẵn") + " ***")

    per_problem: list[dict] = []
    streak: list[tuple[str, str]] = []               # các bài sinh hỏng liên tiếp
    for i, problem in enumerate(problems, 1):
        result_path = out_root / problem.id / "result.json"
        gen_marker = out_root / problem.id / "_generation.json"

        if args.aggregate_only:
            if result_path.exists():
                per_problem.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue

        # Resume kiểm dấu vết của ĐÚNG pha đang chạy: pha sinh nhìn _generation.json,
        # pha chấm / all nhìn result.json. Nhờ vậy chạy lại --phase judge không bị
        # coi các bài mới sinh (chưa có result.json) là "đã xong".
        resume_marker = gen_marker if args.phase == "generate" else result_path
        if args.resume and resume_marker.exists():
            if result_path.exists():
                per_problem.append(json.loads(result_path.read_text(encoding="utf-8")))
            print(f"[{i}/{len(problems)}] {problem.id}  (dùng lại kết quả cũ)")
            continue

        print(f"\n[{i}/{len(problems)}] {problem.id} — {problem.title}  "
              f"({len(problem.correct)} correct / {len(problem.incorrect)} incorrect, "
              f"checker={problem.checker_kind})")
        try:
            if args.phase == "generate":
                rec = run_problem_generate(problem, out_root, args)
            elif args.phase == "judge":
                rec = run_problem_judge(problem, out_root, args)
            else:
                rec = run_problem(problem, out_root, args)
        except KeyboardInterrupt:
            print("\nDừng theo yêu cầu — gộp kết quả đã có...")
            break
        except Exception as e:                       # lưới an toàn cuối cùng
            rec = {"id": problem.id, "status": "crashed",
                   "error": f"{type(e).__name__}: {e}"[:500]}
            save_json(rec, out_root / problem.id / "result.json")

        per_problem.append(rec)
        if rec.get("status") == "llm_unavailable":
            # LLM hỏng thì bài sau cũng hỏng — dừng hẳn thay vì quét hết danh sách.
            print(f"\n[DỪNG] LLM không dùng được: {rec['error']}\n"
                  f"Sửa kết nối/token LLM rồi chạy lại — bài này sẽ được sinh lại từ đầu.")
            save_json({"aggregate": aggregate(per_problem), "problems": per_problem}, results_path)
            return 3
        # Nhiều bài LIÊN TIẾP hỏng cùng MỘT loại lỗi gần như chắc chắn là lỗi của
        # pipeline/hạ tầng (vd endpoint đổi định dạng phản hồi), không phải của bài.
        # Gỡ dấu các bài đó (sinh lại sau khi sửa) và dừng — nếu không, một lỗi hệ
        # thống sẽ âm thầm biến cả nghìn bài thành "bộ test rỗng" của phương pháp.
        if rec.get("status") == "generation_failed":
            streak.append((problem.id, rec.get("error", "").split(":")[0]))
            if len(streak) >= SYSTEMATIC_STREAK and len({e for _, e in streak[-SYSTEMATIC_STREAK:]}) == 1:
                for pid, _ in streak[-SYSTEMATIC_STREAK:]:
                    shutil.rmtree(out_root / pid, ignore_errors=True)
                print(f"\n[DỪNG] {SYSTEMATIC_STREAK} bài liên tiếp hỏng cùng lỗi "
                      f"{streak[-1][1]} — nghi lỗi hệ thống, đã gỡ dấu để sinh lại. "
                      f"Xem lỗi: {rec.get('error', '')[:200]}")
                save_json({"aggregate": aggregate(per_problem), "problems": per_problem}, results_path)
                return 4
        else:
            streak.clear()
        if rec.get("status") == "ok":
            c = rec["confusion"]
            print(f"  → TP={c['TP']} TN={c['TN']} FP={c['FP']} FN={c['FN']}"
                  + (f" (loại {c['excluded']})" if c.get("excluded") else "")
                  + f"  P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}"
                  + ("   [FP > 0 — kiểm tra tính hợp lệ của input sinh ra]" if c["FP"] else ""))
        elif rec.get("status") == "generated":
            g = rec.get("generation", {})
            print(f"  → đã sinh {g.get('total_saved', '?')} test "
                  f"(chưa chấm — chạy --phase judge để chấm)")
        else:
            print(f"  → {rec['status']}: {rec.get('error', rec.get('note', ''))[:160]}")

        save_json({"aggregate": aggregate(per_problem), "problems": per_problem},
                  results_path)                      # ghi tăng dần, chống mất khi crash

    final = {
        "config": {k: v for k, v in vars(args).items()},
        "unmatched_ids": missing,
        "aggregate": aggregate(per_problem),
        "problems": per_problem,
    }
    save_json(final, results_path)

    agg, micro = final["aggregate"], final["aggregate"]["micro"]
    print("\n" + "=" * 64)
    print(f"Đã chấm {agg['problems_scored']}/{agg['problems_total']} bài")
    print(f"  trạng thái : {agg['problems_by_status']}")
    print(f"  TP={micro['TP']}  TN={micro['TN']}  FP={micro['FP']}  FN={micro['FN']}"
          f"   (loại khỏi ma trận: {micro.get('excluded', 0)})")
    print(f"  micro : P={micro['precision']:.4f}  R={micro['recall']:.4f}  "
          f"F1={micro['f1']:.4f}  Acc={micro['accuracy']:.4f}")
    print(f"  macro : P={agg['macro']['precision']:.4f}  R={agg['macro']['recall']:.4f}  "
          f"F1={agg['macro']['f1']:.4f}")
    print(f"  kill-rate={micro['kill_rate']:.4f} (lời giải sai bị bắt)  "
          f"false-alarm={micro['false_alarm_rate']:.4f} (lời giải đúng bị loại oan)")
    if micro.get("TP_beyond_sample") or micro.get("TP_caught_by_sample"):
        print(f"  giá trị gia tăng so với test mẫu trong đề: "
              f"{micro['TP_beyond_sample']}/{micro['TP']} lời giải sai "
              f"({micro['added_value'] * 100:.1f}%) chỉ bộ test sinh ra mới bắt được")
    if agg["problems_with_false_alarm"]:
        print(f"  [!] {len(agg['problems_with_false_alarm'])} bài có FP > 0: "
              f"{agg['problems_with_false_alarm'][:10]}")
    print(f"\nKết quả: {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
