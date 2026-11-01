"""
Hệ thống tổng hợp bộ chấm cho Lập trình Thi đấu (Competitive Programming Judge Synthesis System)
Điểm vào chính của chương trình.

Cách sử dụng (chỉnh sửa trực tiếp khối __main__ bên dưới):
  python main.py

Sử dụng theo chương trình (Programmatic):
  from main import generate_judge
  summary = generate_judge(problem, oracle_code, language_id)
"""

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from pipelines.analysis          import (analyze_capability, answer_bound_violation,
                                        extract_constraints, save_capability)
from pipelines.planning          import plan_tests, save_plan, flatten_families, compile_dsl
from pipelines.hidden_planner     import plan_hidden_patterns
from pipelines.llm               import chat_messages, extract_tag
from pipelines.synthesis         import (
    render_theme_task, parse_commands, command_type, plan_type_commands, run_commands,
    type_id, excerpt, save_theme_generator, save_family_tests,
)
from pipelines.validation        import sanity_check, validate_inputs
from pipelines.validator_builder import build_validator
from pipelines.execution         import run_oracle_batch, LANG
from pipelines.evaluation        import evaluate_testcase_multi, save_evaluation
from pipelines.output_analysis   import (
    output_distribution, detect_trivial_vulnerability,
    check_target_matches, summarize_trivial_killing,
)
from pipelines.diversity         import (
    size_profile, input_diversity, diversity_profile, subcase_shortfall,
    intra_case_diversity,
)
from pipelines.taxonomy          import is_single_instance, has_uniform_values

# --------------------------------------------------------------------------- #
# Các hàm hỗ trợ
# --------------------------------------------------------------------------- #

def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")[:40] or "family"

def name_of(family: dict) -> str:
    return family.get("name", "unnamed")

def entry_quality(entry: dict, trivial_labels: list[str]) -> tuple:
    """
    Khoá xếp hạng để so hai lần sinh của cùng một họ kiểm thử. Lớn hơn là tốt hơn.

    Ưu tiên theo thứ tự: giết được nhiều lời giải sai thật hơn → không bị suy
    biến (các tệp không giống hệt nhau) → đầu vào lớn hơn.
    """
    return (
        real_kill_count(entry, trivial_labels),
        0 if (entry.get("input_diversity") or {}).get("degenerate") else 1,
        entry.get("input_bytes", 0),
    )


def killed_labels(entry: dict) -> list[str]:
    return (entry.get("metrics") or {}).get("killed") or []


def real_kill_count(entry: dict, trivial_labels: list[str]) -> int:
    """
    Số lời giải sai THẬT bị họ kiểm thử này loại, không tính trivial solver.

    Các bộ giải in hằng số được tiêm vào pool để đo rủi ro dương tính giả, nhưng
    chúng bị giết bởi hầu như mọi bộ test hợp lệ. Gộp chúng vào kill_rate làm chỉ
    số này gần như không bao giờ chạm 0, che mất đúng những family cần sinh lại.
    """
    killed = (entry.get("metrics") or {}).get("killed") or []
    return sum(1 for label in killed if label not in trivial_labels)

def _log(verbose: bool, *args):
    if verbose:
        print(*args, flush=True)

def build_trivial_solvers(capability: dict) -> list[dict]:
    """
    Xây dựng các bộ giải Python luôn in ra một đáp án được mã hóa cứng.
    Một bộ kiểm thử tốt phải LOẠI tất cả chúng (loại = có ít nhất một trường hợp kiểm thử tạo ra đầu ra sai).
    Được xây dựng từ answer_space.trivial_outputs trong quá trình phân tích năng lực (capability analysis).
    """
    trivial_outputs = capability.get("answer_space", {}).get("trivial_outputs", [])
    py_id = LANG.get("python", 71)
    solvers = []
    for val in trivial_outputs:
        code = (
            "import sys\n"
            "lines=[l.strip() for l in sys.stdin.read().splitlines() if l.strip()]\n"
            "t=int(lines[0]) if lines else 1\n"
            f"print('\\n'.join(['{val}']*t))\n"
        )
        solvers.append({
            "code": code,
            "language_id": py_id,
            "label": f"trivial_print_{val}",
        })
    return solvers

# --------------------------------------------------------------------------- #
# Phần lõi: MỘT chủ đề = MỘT generator testlib, mỗi case là một nhánh `-type`
# --------------------------------------------------------------------------- #

# Số vòng sửa generator của một chủ đề. Mỗi vòng: 1 lời gọi LLM, 1 lần biên dịch
# + chạy mọi lệnh, 1 lần validator, 1 lần oracle — tất cả theo lô.
MAX_THEME_ITERS = 6

# Số vòng liên tiếp validator từ chối MỘT case với CÙNG một lỗi trước khi bỏ
# case đó. Validator từ chối lặp lại gần như chắc chắn là đặc tả case mâu thuẫn
# với đề (ví dụ đòi "điểm trùng nhau" trong khi đề bảo đảm mọi điểm phân biệt) —
# sửa mã không cứu được, và case đó kéo cả chủ đề đốt thêm lượt LLM.
STUCK_THRESHOLD = 3

# Số tệp tối thiểu cho family `scale == "small"`: rẻ cả lúc sinh lẫn lúc chấm,
# và giá trị của nó nằm ở việc phủ NHIỀU cấu trúc nhỏ khác nhau.
SMALL_SCALE_FILES = 8

MAX_FAILURES_IN_FEEDBACK = 8


@dataclass
class _Case:
    """Một họ kiểm thử (case) bên trong chủ đề — một nhánh của generator."""
    idx: int
    family: dict
    spec: dict                     # đặc tả đã qua compile_dsl
    tid: str                       # giá trị của `-type`
    k: int                         # số test cần sinh
    single_instance: bool
    uniform_values: bool


@dataclass
class _CaseRun:
    """Kết quả một vòng của một case: các test hợp lệ + vấn đề cần phản hồi."""
    commands: list = field(default_factory=list)     # lệnh của từng test giữ lại
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    all_valid: list = field(default_factory=list)    # kể cả bản trùng (đo đa dạng)
    problems: list = field(default_factory=list)
    oracle_time: float = 0.0
    oracle_memory: int = 0
    dropped_dupes: int = 0
    diversity: dict = field(default_factory=dict)
    shortfall: dict | None = None
    intra: dict = field(default_factory=dict)


@dataclass
class _Attempt:
    code: str
    analysis: str = ""
    runs: dict = field(default_factory=dict)         # tid -> _CaseRun
    feedback: str = ""
    rejections: dict = field(default_factory=dict)   # tid -> [chữ ký lỗi validator]

    def score(self) -> tuple:
        clean = sum(1 for r in self.runs.values() if r.inputs and not r.problems)
        return clean, sum(len(r.inputs) for r in self.runs.values())


def _validator_signature(message: str) -> str:
    """
    Rút thông báo từ chối của validator thành 'loại lỗi', bỏ số liệu cụ thể:
    "n equals to 0, violates [1, 100] (line 1)" và cùng lỗi ở line 4 là MỘT lỗi.
    """
    return re.sub(r"[^a-z]+", " ", message.lower()).strip()[:80]


def _evaluate_theme(code: str, commands: list[list[str]], cases: list[_Case],
                    validator_code: str, oracle_code: str, language_id: int,
                    multi_test: bool, answer_bounds: list[dict] | None = None) -> _Attempt:
    """
    Chạy MỌI lệnh của chủ đề → sanity → validator → khử trùng → oracle → các cổng
    đa dạng. Điền `runs` và `feedback` (rỗng = đạt hoàn toàn).
    """
    att = _Attempt(code, runs={c.tid: _CaseRun() for c in cases})
    by_tid = {c.tid: c for c in cases}
    failures: list[str] = []            # lỗi theo lệnh
    unplanned = 0                       # lệnh không chạy được vì sai -type

    by_type: dict[str, list[list[str]]] = {}
    for args in commands:
        t = command_type(args)
        if t in by_tid:
            by_type.setdefault(t, []).append(args)
            continue
        unplanned += 1
        if t is None:
            failures.append(f"`./gen {' '.join(args)}` has no -type option.")
        else:
            failures.append(f"`./gen {' '.join(args)}` uses unknown or dropped type '{t}'. "
                            f"Valid types: {', '.join(by_tid)}.")

    planned: list[tuple[str, list[str]]] = []
    for c in cases:
        cmds = by_type.get(c.tid, [])
        if not cmds:
            att.runs[c.tid].problems.append(
                f"type `{c.tid}` has no commands; give at least {c.k} different ones.")
        planned += [(c.tid, a) for a in plan_type_commands(cmds, c.k)]

    compile_error, outcomes = run_commands(code, [a for _, a in planned])
    if compile_error is not None:
        att.feedback = f"The generator failed to COMPILE:\n{compile_error[:3000]}"
        return att

    produced = []
    for (tid, _), o in zip(planned, outcomes):
        if o.ok and (why := sanity_check(o.stdout)):
            o.ok, o.error = False, why
        if o.ok:
            produced.append((tid, o))
        else:
            failures.append(f"[type {tid}] Command `{o.command}` failed: {o.error}")

    try:
        verdicts = validate_inputs(validator_code, [o.stdout for _, o in produced])
    except RuntimeError as e:              # validator đã qua giám sát — không nên xảy ra
        att.feedback = str(e)
        return att
    for (tid, o), (ok, msg) in zip(produced, verdicts):
        run = att.runs[tid]
        if not ok:
            failures.append(f"[type {tid}] Validation FAILED for `{o.command}`:\n{msg}\n"
                            f"Generated input (beginning):\n```\n{excerpt(o.stdout)}\n```")
            att.rejections.setdefault(tid, []).append(_validator_signature(msg))
            continue
        run.all_valid.append(o.stdout)
        if o.stdout in run.inputs:
            run.dropped_dupes += 1
            continue
        run.inputs.append(o.stdout)
        run.commands.append(o.args)

    # Oracle trên mọi test giữ lại của cả chủ đề — MỘT lần biên dịch.
    flat = [(tid, i) for tid, run in att.runs.items() for i in range(len(run.inputs))]
    oracle_res = run_oracle_batch(oracle_code, language_id,
                                  [att.runs[t].inputs[i] for t, i in flat])
    keep: dict[str, list[int]] = {tid: [] for tid in att.runs}
    for (tid, i), r in zip(flat, oracle_res):
        run = att.runs[tid]
        if not r.get("ok"):
            run.problems.append(
                f"type `{tid}`: the reference solution failed ({r.get('status')}) on "
                f"`./gen {' '.join(run.commands[i])}` — the input is probably outside what the "
                f"problem allows or too large to solve in time.")
            continue
        # Cam kết của đề về ĐÁP ÁN (vd. "nhiên liệu ≤ 10^9", 1011_C): validator chỉ kiểm
        # input nên không bắt được; test có đáp án vượt cam kết làm các lời giải đúng
        # bất đồng → vô giá trị. Loại và báo lại cho LLM.
        if why := answer_bound_violation(r.get("stdout", ""), answer_bounds):
            run.problems.append(f"type `{tid}`: `./gen {' '.join(run.commands[i])}` — {why}.")
            continue
        keep[tid].append(i)
        run.outputs.append(r.get("stdout", ""))
        run.oracle_time += r.get("time", 0.0) or 0.0
        run.oracle_memory = max(run.oracle_memory, r.get("memory", 0) or 0)
    for tid, run in att.runs.items():
        run.inputs = [run.inputs[i] for i in keep[tid]]
        run.commands = [run.commands[i] for i in keep[tid]]

    for c in cases:
        run = att.runs[c.tid]
        if not run.all_valid:
            if by_type.get(c.tid):
                run.problems.append(f"type `{c.tid}`: none of its commands produced a valid test.")
            continue
        # Validator chỉ kiểm input HỢP LỆ, không kiểm generator làm đúng việc được
        # giao. Các kiểu bỏ bê spec lọt qua validator được bắt ở đây.
        run.diversity = input_diversity(run.all_valid, c.spec)
        run.shortfall = subcase_shortfall(run.inputs, c.spec, multi_test)
        run.intra = intra_case_diversity(run.inputs, run.outputs, multi_test)
        if c.single_instance:
            continue                        # không gian input chỉ có một điểm
        n = len(run.all_valid)
        if run.diversity.get("degenerate"):
            run.problems.append(
                f"type `{c.tid}`: all {n} commands produce the SAME test. Commands of one "
                f"type must differ in sizes/parameters, and the branch must draw its data "
                f"with rnd so a different command line gives different data.")
        elif run.diversity.get("cosmetic"):
            run.problems.append(
                f"type `{c.tid}`: the {n} tests are only PERMUTATIONS of one dataset — "
                f"shuffling is not randomisation. Draw the values themselves with rnd "
                f"(sizes, coordinates, weights, shape parameters), keeping the property "
                f"the type targets.")
        if run.intra.get("degenerate") and not c.uniform_values:
            run.problems.append(
                f"type `{c.tid}`: the sub-testcases inside one file are identical "
                f"({run.intra['reason']}). They must differ in size and data.")
        if run.shortfall:
            run.problems.append(
                f"type `{c.tid}`: too few sub-testcases — the spec requires "
                f"min_subcases={run.shortfall['required']} but T={run.shortfall['worst']} "
                f"(T per test: {run.shortfall['counts']}).")
        # SUY BIẾN ĐÁP ÁN: các test khác nhau nhưng oracle trả CÙNG một đáp án cho
        # tất cả → case thực chất chỉ kiểm một tình huống. Miễn case quy mô max và
        # case mà một đáp án duy nhất chính là bản chất (giá trị đồng nhất).
        answers = {o.strip() for o in run.outputs}
        if (len(run.outputs) >= 3 and len(answers) == 1 and not c.uniform_values
                and c.family.get("scale") != "max"):
            run.problems.append(
                f"type `{c.tid}`: all {len(run.outputs)} tests are different but the "
                f"reference solution gives the SAME answer {next(iter(answers))[:60]!r} for "
                f"every one — the type tests a single situation. Realise its structure in "
                f"genuinely different ways (parity, positions, counts) so answers differ.")

    parts = []
    if failures:
        parts.append(f"{len(failures)} of {len(planned) + unplanned} commands produced no valid "
                     f"test. First "
                     f"{min(len(failures), MAX_FAILURES_IN_FEEDBACK)}:\n\n"
                     + "\n\n".join(failures[:MAX_FAILURES_IN_FEEDBACK]))
    problems = [p for run in att.runs.values() for p in run.problems]
    if problems:
        parts.append("Problems per type:\n" + "\n".join(f"- {p}" for p in problems))
    if parts:
        parts.append("Reflect on why, then revise the generator program and/or the commands. "
                     "Do not change the logic of branches that already work, but output the "
                     "COMPLETE generator source again (every branch, includes and main) — never "
                     "a diff or an 'unchanged' placeholder — and the full list of commands.")
    att.feedback = "\n\n".join(parts)
    return att


def _process_theme(
        theme: str,
        cases: list[_Case],
        problem_statement: str,
        oracle_code: str,
        language_id: int,
        oracle_lang: str,
        solver_pool: list[dict],
        capability: dict,
        validator_code: str,
        verbose: bool,
        feedback: str = "",
        log_dir: Path | None = None,
        log_prefix: str = "",
) -> dict | None:
    """
    Sinh + sửa MỘT generator testlib cho cả chủ đề, rồi thu test của từng case.
    Test không được ghi ra đĩa ở đây (xem `_save_theme`) để vòng sinh lại theo
    kill-rate có thể so bản mới với bản cũ trước khi chọn. Chỉ nguyên văn phản
    hồi LLM từng vòng được ghi vào `log_dir` để tra cứu khi vòng nào hỏng.

    Trả {"code", "analysis", "entries": [(case, run, entry)]} hoặc None.
    """
    multi_test = capability.get("multi_test_case", False)
    per_type = max(c.k for c in cases)
    task = render_theme_task(problem_statement, theme, [(c.tid, c.spec) for c in cases],
                             oracle_code, oracle_lang, validator_code, per_type,
                             feedback=feedback)
    messages = [{"role": "user", "content": task}]
    active = list(cases)
    stuck: dict[str, dict[str, int]] = {}
    best: _Attempt | None = None

    for it in range(1, MAX_THEME_ITERS + 1):
        try:
            resp = chat_messages(messages)
        except Exception as e:
            _log(verbose, f"    [LLM lỗi] {e}")
            break
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{log_prefix}round{it}.txt").write_text(resp, encoding="utf-8")
        code = extract_tag(resp, "generator_cpp")
        commands, cmd_errors = parse_commands(extract_tag(resp, "commands") or "")
        if code and "registerGen" not in code:
            # LLM gửi đoạn vá ("chỉ thay nhánh X") thay vì chương trình — biên
            # dịch chắc chắn hỏng, báo thẳng thay vì tốn một lần chạy judge.
            code = None
        if not code or not commands:
            fb = ("Your answer must contain a <generator_cpp> block with the COMPLETE C++ "
                  "program (includes, registerGen, every -type branch — not a diff or a "
                  "fragment) and a <commands> block with lines like `./gen -type <id> -n 10`.")
            if cmd_errors:
                fb += "\nRejected command lines:\n" + "\n".join(cmd_errors[:10])
            _log(verbose, f"    [vòng {it}/{MAX_THEME_ITERS}] thiếu "
                          f"{'generator' if not code else 'lệnh'} ({len(resp)} ký tự phản hồi)")
        else:
            att = _evaluate_theme(code, commands, active, validator_code,
                                  oracle_code, language_id, multi_test,
                                  capability.get("_answer_bounds"))
            att.analysis = extract_tag(resp, "analysis") or ""
            # Lệnh bị loại (trùng, ký tự shell) chỉ kèm theo khi còn lỗi khác: các
            # lệnh còn lại đã đủ test thì không đáng tốn thêm một vòng LLM.
            if cmd_errors and att.feedback:
                att.feedback = ("Rejected command lines:\n" + "\n".join(cmd_errors[:10])
                                + "\n\n" + att.feedback)
            clean, total = att.score()
            _log(verbose, f"    [vòng {it}/{MAX_THEME_ITERS}] {len(commands)} lệnh → "
                          f"{total} test hợp lệ, {clean}/{len(active)} case đạt")
            if not att.feedback:
                best = att                  # đạt hoàn toàn — luôn thắng
                break
            if best is None or att.score() > best.score():
                best = att
            fb = att.feedback
            _log(verbose, f"      {fb.splitlines()[0][:150]}")

            # Case bị validator từ chối CÙNG một lỗi nhiều vòng liền → bỏ case đó.
            for tid in list(stuck):
                if tid not in att.rejections:
                    stuck.pop(tid)
            for tid, sigs in att.rejections.items():
                counts = stuck.setdefault(tid, {})
                for sig in set(sigs):
                    counts[sig] = counts.get(sig, 0) + 1
                for sig in list(counts):
                    if sig not in sigs:
                        counts.pop(sig)
                if counts and max(counts.values()) >= STUCK_THRESHOLD and len(active) > 1:
                    active = [c for c in active if c.tid != tid]
                    _log(verbose, f"    [bỏ case] `{tid}`: validator từ chối cùng một lỗi "
                                  f"{STUCK_THRESHOLD} vòng liền — đặc tả nhiều khả năng mâu "
                                  f"thuẫn với đề")
                    fb += (f"\n\nType `{tid}` has been DROPPED (it keeps violating the same "
                           f"constraint); remove its commands.")
        # Phản tư: LLM thấy lại câu trả lời của mình + phản hồi; chỉ giữ lượt gần
        # nhất để hội thoại không phình theo số vòng.
        messages = [messages[0], {"role": "assistant", "content": resp},
                    {"role": "user", "content": fb + "\n\nAnswer again in the same format."}]

    if best is None:
        return None
    if best.feedback:
        _log(verbose, f"    [chưa hoàn hảo] dùng lần thử tốt nhất: "
                      f"{best.score()[0]}/{len(cases)} case đạt, {best.score()[1]} test")

    entries = []
    for c in cases:
        run = best.runs.get(c.tid)
        if not run or not run.inputs:
            _log(verbose, f"    [bỏ] {c.tid}: không có test hợp lệ")
            continue
        eval_result = None
        if solver_pool:
            try:
                eval_result = evaluate_testcase_multi(run.inputs, run.outputs, solver_pool)
                m = eval_result["metrics"]
                _log(verbose, f"    [eval {c.tid}] kill_rate={m['kill_rate']:.2f}  "
                              f"killed={m['killed']}")
            except Exception as e:
                _log(verbose, f"    [eval error] {e}")
        entries.append((c, run, _make_entry(c, run, eval_result)))
    return {"code": best.code, "analysis": best.analysis, "entries": entries}


def _family_dirname(case: _Case) -> str:
    return f"{case.idx:02d}_{_slug(name_of(case.family))}"


ORACLE_OUTPUT_KEEP = 2000


def _short_output(out: str) -> str:
    """Output oracle cho summary.json: đáp án dài (cỡ MB) thay bằng băm — summary.json
    từng phình tới 200 MB/bài vì nhúng nguyên output. Phân bố đáp án vẫn đếm đúng."""
    if len(out) <= ORACLE_OUTPUT_KEEP:
        return out
    from pipelines.consensus import token_digest
    return f"<{len(out)} bytes sha256:{token_digest(out)}>"


def _make_entry(case: _Case, run: _CaseRun, eval_result: dict | None) -> dict:
    family = case.family
    entry = {
        "theme": family.get("theme", "freeform"),
        "case": family.get("case", ""),
        "taxonomy_key": family.get("taxonomy_key", ""),
        "priority": family.get("priority", ""),
        "scale": family.get("scale", ""),
        "name": name_of(family),
        "type": case.tid,
        "commands": ["./gen " + " ".join(c) for c in run.commands],
        "dir": "",
        "input_bytes": sum(len(x) for x in run.inputs),
        "output_lines": sum(o.count("\n") for o in run.outputs),
        "oracle_time": run.oracle_time,
        "oracle_memory": run.oracle_memory,
        "oracle_output": _short_output(run.outputs[0] if run.outputs else ""),  # phân tích phân bố đáp án
        "target_answer": family.get("target_answer", ""),
        "single_instance": case.single_instance,
        "uniform_values": case.uniform_values,
        "input_diversity": run.diversity,
        "subcase_shortfall": run.shortfall,
        "intra_case_diversity": run.intra,
        "open_problems": run.problems,
    }
    if eval_result:
        entry["metrics"] = eval_result["metrics"]
        entry["_eval"] = eval_result
    return entry


def _save_theme(theme_dir: Path, result: dict, verbose: bool) -> list[dict]:
    """Ghi generator + commands của chủ đề và test của từng case. Trả các entry."""
    entries = result["entries"]
    save_theme_generator(theme_dir, result["code"],
                         {c.tid: run.commands for c, run, _ in entries}, result["analysis"])
    saved = []
    for case, run, entry in entries:
        family_dir = theme_dir / _family_dirname(case)
        shutil.rmtree(family_dir, ignore_errors=True)
        save_family_tests(family_dir, case.spec, case.tid,
                          run.commands, run.inputs, run.outputs)
        if ev := entry.pop("_eval", None):
            save_evaluation(ev, family_dir)
        entry["dir"] = str(family_dir)
        _log(verbose, f"    -> {theme_dir.name}/{family_dir.name}  ({len(run.inputs)} test"
                      + (f", bỏ {run.dropped_dupes} trùng" if run.dropped_dupes else "")
                      + f", {entry['input_bytes']} bytes in, {entry['oracle_time']:.3f}s oracle)")
        saved.append(entry)
    return saved


def _theme_new_kills(result: dict | None, trivial_labels: list[str],
                     already_killed: set[str]) -> set[str]:
    """Các lời giải sai THẬT mà chủ đề này bắt thêm được (so với các chủ đề trước)."""
    if not result:
        return set()
    kills: set[str] = set()
    for _, _, entry in result["entries"]:
        kills |= set(killed_labels(entry))
    return kills - set(trivial_labels) - already_killed


# --------------------------------------------------------------------------- #
# Bộ điều phối chính
# --------------------------------------------------------------------------- #

def generate_judge(
        problem_statement: str,
        oracle_code: str,
        language_id: int,
        out_dir: str = "tests_out",
        max_per_category: int | None = None,
        solver_pool: list[dict] | None = None,
        verbose: bool = True,
        files_per_family: int = 2,
        eval_during_generation: bool = False,
        constraints: dict | None = None,
        use_taxonomy: bool = True,
        min_priority: str = "medium",
) -> dict:
    """
    Quy trình đầy đủ gồm 3 giai đoạn:
      PROMPT1 → phân tích năng lực (capability analysis)
      PROMPT2 → kế hoạch kiểm thử (dương tính / âm tính / hiệu năng)
      Validator Agent → MỘT validator testlib (C++), giám sát bằng test mẫu
      Generator Agent → MỘT generator testlib cho MỖI CHỦ ĐỀ; mỗi case của chủ
                        đề là một nhánh `-type`, test sinh bằng lệnh cmd
      + thực thi oracle + đánh giá đa bộ giải (tùy chọn)
    Mọi chương trình chạy trên máy chấm local (container tcgen-judge).

    solver_pool (tùy chọn, Giai đoạn 5):
      [{"code": "...", "language_id": 71, "label": "brute_force"}, ...]

    Bố cục đầu ra:
      out_dir/capability.json
      out_dir/test_plan.json
      out_dir/_validator.cpp
      out_dir/<chủ đề>/_generator.cpp + commands.txt + _analysis.txt
      out_dir/<chủ đề>/<i>_<case>/input_k.txt + output_k.txt + _audit.json
      out_dir/summary.json
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _log(verbose, "=" * 60)

    _LANG_NAME = {v: k for k, v in LANG.items()}
    oracle_lang = _LANG_NAME.get(language_id, "unknown")

    # ---- Phase 0 — Trích xuất ràng buộc + test mẫu (dùng lại cho cả 3 giai đoạn sau) ----
    _log(verbose, "PHASE 0  Constraint & Sample Extraction")
    _log(verbose, "=" * 60)
    # Bên gọi có thể truyền sẵn `constraints` (benchmark đã trích để kiểm chứng
    # oracle từ trước) — khi đó bỏ qua lời gọi LLM lặp lại.
    constraints = constraints or extract_constraints(problem_statement)
    (out / "constraints.json").write_text(
        json.dumps(constraints, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(verbose, f"  variables : {[v.get('name') for v in constraints.get('variables', [])]}")
    _log(verbose, f"  samples   : {len(constraints.get('sample_inputs', []))}")
    if err := constraints.get("_error"):
        _log(verbose, f"  [warn] {err}")

    # ---- Phase 1 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 1  Capability Analysis")
    _log(verbose, "=" * 60)
    capability = analyze_capability(problem_statement, oracle_code, oracle_lang, constraints)
    # Các câu "it is guaranteed that ..." trước đây chỉ tới được bước LẬP KẾ HOẠCH,
    # không tới bộ sinh — nên bộ sinh không biết input bắt buộc phải là palindrome
    # (1109_B) và validator từ chối 5 lần liên tiếp. Gắn vào capability để
    # compile_dsl chuyển thành ràng buộc cứng trong spec của MỌI family.
    capability["_guarantees"] = list(constraints.get("guarantees") or [])
    capability["_answer_bounds"] = list(constraints.get("answer_bounds") or [])
    if capability["_answer_bounds"]:
        _log(verbose, f"  answer bounds: {[(b.get('min'), b.get('max'), b.get('exempt')) for b in capability['_answer_bounds']]}")
    save_capability(capability, out)
    _log(verbose, f"  algorithms : {capability.get('required_algorithms', [])}")
    if cx := capability.get("complexity_expectations"):
        oc = cx.get("oracle_complexity", {})
        _log(verbose, f"  complexity : oracle={cx.get('expected')} "
                      f"({oc.get('est_ops_str', '?')} ops)  "
                      f"budget={cx.get('budget_ops', 0):.2e}  "
                      f"[{cx.get('source')}, conf={cx.get('confidence', 0):.2f}]")
        if deriv := oc.get("derivation"):
            _log(verbose, f"               why: {deriv}")
        for t in cx.get("tle", []):
            _log(verbose, f"               TLE {t['label']:<12} ~{t.get('est_ops_str', '?')} ops  {t.get('reason', '')[:60]}")
        for t in cx.get("borderline", []):
            _log(verbose, f"               [borderline] {t['label']} ~{t.get('est_ops_str', '?')} ops")
        for w in cx.get("warnings", []):
            _log(verbose, f"               [warn] {w}")
    if ans := capability.get("answer_space", {}):
        _log(verbose, f"  answer_space : type={ans.get('type')}  "
                      f"values={ans.get('values')}  "
                      f"trivial={ans.get('trivial_outputs')}")

    # ---- Phase 2 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 2  Test Planning")
    _log(verbose, "=" * 60)
    test_plan = plan_tests(problem_statement, capability, oracle_code, oracle_lang,
                           constraints=constraints, use_taxonomy=use_taxonomy,
                           min_priority=min_priority)
    save_plan(test_plan, out)
    if report := test_plan.get("_validation_report", {}):
        _log(verbose, f"  DSL validation: {report.get('kept')} valid, "
                      f"{len(report.get('removed', []))} removed")
        for w in report.get("warnings", []):
            _log(verbose, f"  [warn] {w}")
    if tx := test_plan.get("_taxonomy"):
        _log(verbose, f"  taxonomy: {tx.get('themes_selected')}/{tx.get('themes_total')} chủ đề, "
                      f"giữ {tx.get('cases_kept')}/{tx.get('cases_considered')} trường hợp "
                      f"({(tx.get('buildable_rate') or 0) * 100:.0f}% dựng được), "
                      f"lọc >= {tx.get('min_priority')}")
        _log(verbose, f"            chủ đề: {tx.get('themes')}")
        _log(verbose, f"            ưu tiên: {tx.get('by_priority')}")

    # ---- Build LLM-supervised Validator (once, reused for all families) ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 0.3  Building LLM-supervised Validator")
    _log(verbose, "=" * 60)
    validator_code = build_validator(capability, problem_statement, verbose=verbose,
                                     constraints=constraints)
    if not validator_code:
        # Không có validator thì generator không bị giám sát gì cả — test sai
        # định dạng hay vượt ràng buộc sẽ lọt thẳng vào bộ test. Dừng ở đây.
        raise RuntimeError("không dựng được validator testlib chấp nhận các test mẫu")
    (out / "_validator.cpp").write_text(validator_code, encoding="utf-8", newline="\n")
    _log(verbose, f"  Validator saved to {out / '_validator.cpp'}")

    # ---- Phase 0.4: Problem-specific hidden patterns ----
    # Chạy SAU validator vì prompt đọc validator như nguồn "hợp lệ" có thẩm quyền.
    # Sinh thêm các family mà điểm gãy đến từ LOGIC RIÊNG của bài (bất biến, luật
    # phá hoà, thuật toán dự kiến) — thứ mà test biên/lớn/suy biến chung không
    # chạm tới. Tên mọi family đã có được truyền vào để tránh sinh lại cái đã có.
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 0.4  Problem-specific Hidden Patterns")
    _log(verbose, "=" * 60)
    existing_names = [f.get("name", "") for f in test_plan.get("families", [])]
    hidden_families = plan_hidden_patterns(
        problem_statement, constraints, oracle_code, validator_code,
        existing_names, verbose=verbose)
    if hidden_families:
        test_plan.setdefault("families", []).extend(hidden_families)
        save_plan(test_plan, out)          # ghi lại plan đã bổ sung
        _log(verbose, f"  +{len(hidden_families)} family pattern ẩn: "
                      f"{[f['name'] for f in hidden_families]}")
    else:
        _log(verbose, "  không có pattern ẩn nào (bài ít logic riêng, hoặc đã phủ hết)")

    # ---- Build trivial solvers (auto-injected into pool to measure false-positive risk) ----
    trivial_solvers = build_trivial_solvers(capability)
    trivial_labels = [s["label"] for s in trivial_solvers]
    # HAI PHA RẠCH RÒI (mặc định): pha sinh chỉ chạy generator + oracle, không
    # chấm bất kỳ bộ giải nào. Toàn bộ việc chấm dồn về pha sau, trên TRỌN BỘ
    # test đã sinh. Đổi lại là mất vòng phản hồi đóng góp biên — nó cần biết
    # từng family bắt được ai NGAY khi sinh xong thì mới sinh lại được.
    if eval_during_generation:
        effective_pool = (solver_pool or []) + trivial_solvers
        real_pool_size = len(solver_pool or [])
    else:
        effective_pool = []
        real_pool_size = 0
        if solver_pool:
            _log(verbose, f"\n  Hai pha rạch ròi: bỏ qua chấm xen kẽ "
                          f"({len(solver_pool)} bộ giải dev + {len(trivial_solvers)} trivial "
                          f"sẽ được chấm ở pha sau trên trọn bộ test)")
    # Tập luỹ tích các lời giải sai đã bị BẤT KỲ family nào bắt. Dùng để đo đóng
    # góp biên của từng family mới thay vì kill-rate tuyệt đối.
    already_killed: set[str] = set()
    # Chỉ báo "đã tiêm" khi THẬT SỰ tiêm vào pool chấm xen kẽ. Ở chế độ hai pha
    # chúng không được tiêm vào đâu cả — dòng này in vô điều kiện sẽ mâu thuẫn
    # trực tiếp với dòng "bỏ qua chấm xen kẽ" ngay phía trên.
    if trivial_solvers and eval_during_generation:
        _log(verbose, f"\n  Đã tiêm {len(trivial_solvers)} trivial solver vào pool "
                      f"chấm xen kẽ: {trivial_labels}")

    # ---- Phase 3 + 4 ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, "PHASE 3+4  Generator Synthesis + Execution")
    _log(verbose, "=" * 60)

    # Kế hoạch giờ là MỘT danh sách phẳng. Ba nhãn positive/negative/performance
    # đã bị bỏ: chúng gây ba lần xoá family im lặng, và đo trên dữ liệu thật thì
    # không dự báo được family nào bắt được lời giải sai. Mỗi family giờ mang
    # `theme` + `case` của taxonomy, và thư mục cũng chia theo chủ đề.
    families_all = flatten_families(test_plan)
    if max_per_category:
        # Hidden families được nối vào CUỐI danh sách, nên cắt thẳng `[:N]` sẽ xoá
        # mất chúng trước tiên. Chúng là các ca hiếm-nhưng-chí-mạng do PHASE 0.4
        # suy ra riêng cho bài — không được để giới hạn "xem nhanh" nuốt mất. Cắt
        # phần taxonomy, GIỮ trọn hidden, rồi ghép lại thành một danh sách duy nhất.
        hidden = [f for f in families_all
                  if f.get("test_intent") == "problem_specific_hidden"]
        capped = [f for f in families_all
                  if f.get("test_intent") != "problem_specific_hidden"][:max_per_category]
        families_all = capped + hidden

    by_theme_count: dict[str, int] = {}
    for f in families_all:
        t = f.get("theme", "freeform")
        by_theme_count[t] = by_theme_count.get(t, 0) + 1

    summary: dict = {
        "capability": capability,
        "test_plan_summary": by_theme_count,
        # Báo cáo độ phủ taxonomy: bao nhiêu chủ đề khớp, bao nhiêu trường hợp
        # được duyệt và bao nhiêu dựng được. Đây là đại lượng đếm được thay cho
        # "LLM nghĩ ra được mấy family".
        "taxonomy": test_plan.get("_taxonomy"),
        "results": [],
        "total_saved": 0,
    }

    _log(verbose, f"\n-- {len(families_all)} family qua {len(by_theme_count)} chủ đề: "
                  f"{by_theme_count} --")
    # MỘT generator cho MỖI CHỦ ĐỀ: gom các family theo `theme` (giữ thứ tự xuất
    # hiện), mỗi family là một nhánh `-type` của generator chủ đề đó.
    themes: dict[str, list[_Case]] = {}
    for i, family in enumerate(families_all):
        spec = compile_dsl(family, capability)
        theme = family.get("theme", "freeform")
        cases = themes.setdefault(theme, [])
        k = max(1, files_per_family)
        # Family `small` rẻ cả lúc sinh lẫn lúc chấm (vài byte mỗi tệp), và giá trị
        # của nó nằm ở việc phủ NHIỀU cấu trúc nhỏ khác nhau — một tệp không đủ.
        if family.get("scale") == "small":
            k = max(k, SMALL_SCALE_FILES)
        cases.append(_Case(
            idx=i, family=family, spec=spec,
            tid=type_id(family.get("case") or name_of(family), {c.tid for c in cases}),
            k=k,
            # Không gian input hợp lệ chỉ là MỘT điểm ("mọi giá trị ở cực đại",
            # "lưới 1×1") — đòi K test khác nhau là đòi điều bất khả thi.
            single_instance=is_single_instance(family.get("taxonomy_key", "")),
            # Giá trị giống nhau TRONG một tệp chính là yêu cầu của case.
            uniform_values=has_uniform_values(family.get("taxonomy_key", "")),
        ))

    for theme, cases in themes.items():
        # Thư mục chia theo CHỦ ĐỀ taxonomy: bench_out/<ID>/<chủ đề>/_generator.cpp,
        # commands.txt và mỗi case một thư mục con chứa test của nó.
        theme_dir = out / theme
        _log(verbose, f"\n  [chủ đề {theme}] {len(cases)} case: {[c.tid for c in cases]}")
        # MỘT chủ đề lỗi KHÔNG được kéo sập cả bài: nuốt lỗi, bỏ qua, đi tiếp —
        # các chủ đề còn lại vẫn dùng được.
        try:
            result = _process_theme(
                theme, cases, problem_statement, oracle_code, language_id, oracle_lang,
                effective_pool, capability, validator_code, verbose,
                log_dir=theme_dir / "_llm")
        except MemoryError:
            # Thiếu RAM là lỗi của MÁY, không phải của chủ đề: bỏ qua sẽ cho ra bộ test
            # thiếu mà vẫn ghi nhận là kết quả của phương pháp. Ném lên để cả bài được
            # sinh lại ở lượt sau (run_benchmark không đánh dấu bài lỗi tài nguyên).
            raise
        except Exception as e:
            _log(verbose, f"    [chủ đề lỗi] {theme}: {type(e).__name__}: {e} — bỏ qua")
            continue
        if not result or not result["entries"]:
            _log(verbose, f"    [chủ đề {theme}] không sinh được test nào")
            continue
        for _, _, entry in result["entries"]:
            entry["trivial_labels"] = trivial_labels

        # ---- Vòng phản hồi kill-rate (chỉ khi chấm xen kẽ) ----
        # Đo ĐÓNG GÓP BIÊN trên lời giải sai THẬT (bỏ trivial solver): case nào
        # không bắt thêm được ai so với các chủ đề trước thì cả generator chủ đề
        # được sinh lại MỘT lần với phản hồi nêu đúng các case đó. Bản mới chỉ
        # được nhận khi bắt thêm được nhiều lời giải hơn.
        if real_pool_size:
            weak = [c.family for c, _, e in result["entries"]
                    if not (set(killed_labels(e)) - set(trivial_labels) - already_killed)]
            if weak:
                _log(verbose, f"    [đóng góp biên = 0] {[name_of(f) for f in weak]} — "
                              f"sinh lại chủ đề với phản hồi")
                retry = _process_theme(
                    theme, cases, problem_statement, oracle_code, language_id, oracle_lang,
                    effective_pool, capability, validator_code, verbose,
                    log_dir=theme_dir / "_llm", log_prefix="retry_",
                    feedback=(
                        "PREVIOUS ATTEMPT ADDED NOTHING for these types: "
                        + ", ".join(f"`{c.tid}` (targets: {c.family.get('targets') or c.family.get('purpose', '')})"
                                    for c in cases if c.family in weak)
                        + f". Their tests were valid but every candidate solution answered them "
                          f"correctly, or they only caught solutions already caught elsewhere "
                          f"({sorted(already_killed) or 'none yet'}). Make those types genuinely "
                          f"hard along their target axis: push sizes toward the legal maximum, "
                          f"drive values to the extremes, and build the DEGENERATE configuration "
                          f"the target describes rather than a small generic instance."),
                )
                old_gain = _theme_new_kills(result, trivial_labels, already_killed)
                new_gain = _theme_new_kills(retry, trivial_labels, already_killed)
                if retry and retry["entries"] and len(new_gain) > len(old_gain):
                    _log(verbose, f"    [sinh lại] nhận bản mới — bắt thêm "
                                  f"{len(new_gain) - len(old_gain)} lời giải")
                    for _, _, entry in retry["entries"]:
                        entry["trivial_labels"] = trivial_labels
                    result = retry
                else:
                    _log(verbose, "    [sinh lại] bản mới không tốt hơn — giữ bản cũ")

        for entry in _save_theme(theme_dir, result, verbose):
            gained = set(killed_labels(entry)) - set(trivial_labels) - already_killed
            already_killed |= set(killed_labels(entry)) - set(trivial_labels)
            entry["marginal_kills"] = sorted(gained)
            summary["results"].append(entry)
            summary["total_saved"] += 1

    # ---- Summary + Quality Gates ----
    _log(verbose, "\n" + "=" * 60)
    _log(verbose, f"Done: {summary['total_saved']} testcases saved to {out_dir}/")

    # Gate F.1 — Category coverage
    by_theme = {}
    for r in summary["results"]:
        by_theme[r.get("theme", "?")] = by_theme.get(r.get("theme", "?"), 0) + 1
    _log(verbose, f"  Theo chủ đề: {by_theme}")
    if not summary["results"]:
        _log(verbose, "  [GATE] WARNING: không lưu được family nào — xem lỗi bộ sinh")

    # Gate D — Output distribution analysis
    if summary["results"]:
        dist = output_distribution(summary["results"])
        summary["output_distribution"] = dist
        _log(verbose, f"  Output distribution: {dist['distinct_outputs']} distinct, "
                      f"dominant={dist['dominant_output']!r} ({dist['dominant_ratio'] * 100:.0f}%)")
        if warn := detect_trivial_vulnerability(dist):
            _log(verbose, f"  [GATE] {warn}")

        # Check target_answer mismatches
        mismatches = check_target_matches(summary["results"])
        if mismatches:
            _log(verbose, f"  [GATE] {len(mismatches)} target_answer mismatch(es):")
            for m in mismatches:
                _log(verbose, f"    {m}")

    # Gate E — Trivial solver killing
    if trivial_labels and summary["results"]:
        triv_summary = summarize_trivial_killing(summary["results"], trivial_labels)
        summary["trivial_killing"] = triv_summary
        if triv_summary["all_trivial_killed"]:
            _log(verbose, f"  [GATE] OK: all trivial solvers killed — {triv_summary['kill_summary']}")
        else:
            survivors = triv_summary["trivial_survivors"]
            _log(verbose, f"  [GATE] FAIL: trivial solver(s) NOT killed: {survivors}")
            _log(verbose, f"         This means a solver that hardcodes the answer may AC!")

    # Gate G - Diversity metrics
    if summary["results"]:
        profile = size_profile(summary["results"])
        summary["size_profile"] = profile
        if profile["tiny_families"] > 0:
            _log(verbose, f"  [GATE] {profile['tiny_families']} family quá nhỏ (<500B) — nghi test sinh cứng")

        # Gate G.2 — bộ sinh có thật sự ngẫu nhiên không
        dprof = diversity_profile(summary["results"])
        summary["diversity_profile"] = dprof
        _log(verbose, f"  Đa dạng đầu vào: {dprof['mean_distinct_ratio'] * 100:.0f}% tệp phân biệt "
                      f"| trong mỗi tệp: dữ liệu {dprof['mean_intra_input_ratio'] * 100:.0f}%, "
                      f"đáp án {dprof['mean_intra_answer_ratio'] * 100:.0f}% dòng phân biệt")
        if uni := dprof["single_answer_families"]:
            _log(verbose, f"  [GATE] {len(uni)} family mà cả tệp chỉ có MỘT đáp án: {uni}")
            _log(verbose, "         Một lời giải chỉ in hằng số cũng qua được các tệp này. "
                          "Chấp nhận được nếu family cố ý ép về một target_answer.")
        if deg := dprof["degenerate_families"]:
            _log(verbose, f"  [GATE] {len(deg)} family sinh ra các tệp GIỐNG HỆT NHAU: {deg}")
            _log(verbose, "         Mọi lệnh của case sinh cùng một test — mỗi family này thực chất chỉ có 1 test.")
        if part := dprof["partial_duplicate_families"]:
            _log(verbose, f"  [GATE] {len(part)} family có tệp trùng lặp một phần: {part}")

    # Average kill rate (excluding trivial solvers)
    if summary["total_saved"] and (solver_pool or trivial_solvers):
        kills = [r["metrics"]["kill_rate"] for r in summary["results"] if "metrics" in r]
        if kills:
            _log(verbose, f"  Average kill rate (incl. trivial): {sum(kills) / len(kills):.2f}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
