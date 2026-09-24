"""
Giai đoạn 2 — Lập kế hoạch Bộ chấm ẩn (Hidden Judge Planning).

Giai đoạn 3 — DSL cho Họ kiểm thử (Test Family DSL) (lược đồ (schema) và kiểm định (validation)).

Chuyển đổi kết quả phân tích năng lực thành một kế hoạch kiểm thử có cấu trúc, bao gồm các họ kiểm thử dương (positive), âm (negative) và hiệu năng (performance).

** DSL - Domain-Specific Language
"""

import json
from pathlib import Path
from typing import TypedDict
from .llm import chat_json, render_prompt

# --------------------------------------------------------------------------- #
# Giai đoạn 3 — DSL cho Họ kiểm thử (Test Family DSL)
# --------------------------------------------------------------------------- #

class TestFamily(TypedDict, total=False):
    """Lược đồ DSL chuẩn (canonical) cho một họ kiểm thử (testcase family)."""
    name: str           # Định danh theo quy ước snake_case
    theme: str          # chủ đề taxonomy
    case: str           # mã trường hợp
    scale: str          # max | min | any
    priority: str       # high | medium | low
    purpose: str        # Mô tả bằng một câu
    structure: str      # Mô tả cụ thể về dạng đầu vào
    targets: str        # Những lời giải hoặc giả định mà trường hợp này nhắm tới
    scaling_strategy: str
    failure_modes: str
    complexity_target: str
    expected_pressure: str
    expected_failures: list   # list[str] — Danh sách các cách tiếp cận sai sẽ thất bại ở trường hợp này
    difficulty: int           # 1–5 (1=trivial, 5=stress)
    expected_discrimination: float  # 0.0–1.0 — Tỷ lệ các lời giải sai bị loại bỏ
    target_answer: str        # Giá trị đầu ra chính xác của Oracle mà họ kiểm thử này buộc phải sinh ra ("0", "1", "YES", ...)


_REQUIRED_KEYS = {"name", "purpose", "structure"}

# Ba nhãn positive/negative/performance đã bị BỎ khỏi luồng. Chúng từng gây ba
# lần xoá family im lặng (xoá sạch positive, rồi xoá sạch performance) và đo trên
# dữ liệu thật thì không dự báo được family nào bắt được lời giải sai. Thay bằng
# `scale` + `priority` từ taxonomy.
#
# `targets` giờ chỉ còn là CẢNH BÁO chứ không xoá family: một family thiếu mô tả
# mục tiêu vẫn sinh test được, mất nó thì chắc chắn không.

def validate_family(family: dict) -> tuple[list[str], list[str]]:
    """
    Kiểm định một từ điển (dict) biểu diễn một họ kiểm thử theo lược đồ DSL.

    Trả về (errors, warnings):

    errors → họ kiểm thử sẽ bị loại bỏ;
    warnings → chỉ được ghi vào nhật ký (log).
    """
    errors: list[str] = []
    warnings: list[str] = []
    for key in _REQUIRED_KEYS:
        if not family.get(key, "").strip():
            errors.append(f"missing or empty required field: '{key}'")

    name = family.get("name", "")
    if not family.get("targets", "").strip():
        warnings.append(f"[{name}] no 'targets' — bộ sinh sẽ không biết nhắm vào lỗi gì")
    if not family.get("randomization", "").strip():
        warnings.append(f"[{name}] no 'randomization' — bộ sinh dễ hardcode dữ liệu")
    if name and not name.replace("_", "").isalnum():
        errors.append(f"name '{name}' should be snake_case alphanumeric")
    # Every family should declare its target answer
    if not family.get("target_answer", "").strip():
        warnings.append(
            f"[{name}] no 'target_answer' — generator may produce wrong answer distribution"
        )
    # Clamp difficulty
    diff = family.get("difficulty")
    if diff is not None:
        try:
            if not (1 <= int(diff) <= 5):
                warnings.append(f"[{name}] difficulty={diff} out of range 1–5")
        except (TypeError, ValueError):
            warnings.append(f"[{name}] difficulty must be integer 1–5")
    return errors, warnings

def validate_test_plan(plan: dict) -> dict:
    """
    Kiểm định toàn bộ kế hoạch kiểm thử.

    Trả về kế hoạch kiểm thử sau khi đã loại bỏ các họ kiểm thử không hợp lệ,
    đồng thời bổ sung khóa '_validation_report'.
    """
    report = {"removed": [], "warnings": [], "kept": 0}
    valid = []
    for fam in plan.get("families", []):
        errs, warns = validate_family(fam)
        report["warnings"].extend(warns)
        if errs:
            report["removed"].append({"family": fam.get("name", "?"), "errors": errs})
        else:
            valid.append(fam)
            report["kept"] += 1
    plan["families"] = valid
    plan["_validation_report"] = report
    return plan

def check_answer_coverage(plan: dict, capability: dict) -> list[str]:
    """
    Cảnh báo nếu có bất kỳ giá trị nào trong answer_space không được họ kiểm thử nào nhắm tới.

    Trả về một danh sách các chuỗi cảnh báo (warning strings).
    """
    warnings: list[str] = []
    ans = capability.get("answer_space", {})
    values_raw = ans.get("values", [])
    if not values_raw:
        return warnings

    # Extract the answer token from "0 = no negative cycle" → "0"
    expected = set()
    for v in values_raw:
        token = str(v).split("=")[0].strip().split()[0].strip()
        if token:
            expected.add(token)

    fams = plan.get("families", [])
    total_families = len(fams)
    covered = {ta for fam in fams
               if (ta := str(fam.get("target_answer", "")).strip()) and ta != "mixed"}

    missing = expected - covered
    for v in sorted(missing):
        warnings.append(
            f"[COVERAGE] answer value '{v}' has no family targeting it — "
            f"solver hardcoding '{v}' may pass ALL tests (false-positive risk)"
        )

    if total_families > 0 and ans.get("distribution_target") == "balanced":
        by_answer: dict[str, int] = {}
        for fam in fams:
            ta = str(fam.get("target_answer", "mixed")).strip()
            by_answer[ta] = by_answer.get(ta, 0) + 1
        dominant = max(by_answer.values(), default=0)
        if total_families > 1 and dominant / total_families > 0.6:
            dominant_ans = max(by_answer, key=lambda k: by_answer[k])
            warnings.append(
                f"[BALANCE] {dominant}/{total_families} families target answer='{dominant_ans}' "
                f"({dominant/total_families*100:.0f}%) — trivial solver may pass"
            )
    return warnings

_CONTAMINATION_INTENT = "state_contamination"


_CONTAMINATION_STRUCTURE = (
    "ONE input file with many test cases (T large, e.g. >= 24) designed so that ANY global/"
    "static state not reset between test cases gets contaminated. Interleave THREE kinds of "
    "groups (use several of each):\n"
    "  (P1) SAME-SIGNATURE / DIFFERENT-PAYLOAD — consecutive cases whose ENTIRE leading "
    "parameter line is byte-for-byte identical (every size AND every limit/budget/threshold, "
    "e.g. n AND k), but with DIFFERENT per-element payload so the correct answer differs. "
    "Catches memo/DP tables keyed on the signature. Do NOT change the limits here and do NOT "
    "keep the payload identical.\n"
    "  (P2) BIG-THEN-SMALL (decreasing size) — a HEAVY case first (largest allowed sizes and "
    "large values that fully populate any array/table/container), immediately followed by "
    "several MINIMAL cases (smallest sizes, e.g. n=1). Catches global containers of EVERY kind "
    "not cleared: plain arrays (leftover entries beyond the current size), and std::vector / "
    "list / deque / map / unordered_map / set / multiset / stack / queue / string (and the "
    "Python list/dict/set/Counter equivalents) that keep growing via push_back/append/insert "
    "or whose entries are never erased, plus frequency/visited tables not zeroed.\n"
    "  (P3) REPEATED-IDENTICAL — emit the EXACT same test case two or three times in a row. "
    "A correct solution must print identical outputs for them; any leaked global accumulator, "
    "counter, or container (vector/list/map/set still holding the previous case's elements) "
    "makes the repeats DIVERGE. Catches running-sum / count / leftover-container bugs.\n"
    "All cases MUST be fully valid. The kill comes from intra-file answer divergence caused by "
    "state surviving across cases, not from any single output value."
)
_CONTAMINATION_TARGETS = (
    "Solutions that fail to reset ANY global/static state between test cases: memoization / DP "
    "tables, frequency or count arrays, visited[]/seen[] flags, AND any global container — "
    "std::vector, list, deque, map / unordered_map, set / multiset, stack, queue, string "
    "(or Python list/dict/set/Counter) — populated with push_back/append/insert and never "
    "cleared, plus prefix-sum buffers and running accumulator variables (sum, max, answer). "
    "The classic 'forgot to clear()/memset/re-init between test cases' bug."
)
_CONTAMINATION_EXPECTED_FAILURES = [
    "solutions memoizing in global state keyed only on size/limit parameters that never reset between test cases",
    "solutions reusing a global array/table without re-zeroing it, so leftover values from a larger earlier case leak into a smaller later case",
    "solutions appending to a global vector/list/deque without clear() between cases",
    "solutions inserting into a global map/unordered_map/set/multiset without clearing it between cases",
    "solutions accumulating into a global variable (sum/count/max) without re-initializing per test case",
]

def _is_contamination_family(fam: dict) -> bool:
    """
    Trả về True nếu một họ kiểm thử là (hoặc được thiết kế để trở thành) họ kiểm thử phát hiện lỗi do trạng thái bị lưu lại giữa các test case.
    """
    if fam.get("test_intent") == _CONTAMINATION_INTENT:
        return True
    needles = ("state contamination", "not reset", "between test cases",
               "across test cases", "global state", "stale cache", "memo leak",
               "reset state", "clear state", "contamination")
    blob = " ".join(str(fam.get(k, "")) for k in
                    ("name", "purpose", "targets", "failure_modes")).lower()
    return any(n in blob for n in needles)

def _canonical_contamination_family() -> dict:
    return {
        "name": "cross_testcase_state_contamination",
        "scale": "any", "priority": "high",
        "target_answer": "mixed",
        "test_intent": _CONTAMINATION_INTENT,
        "purpose": "Expose solutions that fail to reset ANY global/static state (memo, arrays, containers, accumulators) between test cases.",
        "structure": _CONTAMINATION_STRUCTURE,
        "targets": _CONTAMINATION_TARGETS,
        "scaling_strategy": "T >= 24 cases mixing same-signature, big-then-small, and repeated-identical groups; a max-T variant for stress.",
        "failure_modes": "stale value cached under a previous test case is returned for the current one",
        "expected_failures": list(_CONTAMINATION_EXPECTED_FAILURES),
        "difficulty": 4,
        "expected_discrimination": 0.6,
    }

def ensure_contamination_family(plan: dict, capability: dict) -> dict:
    """
    Đối với các bài toán có nhiều test case, bảo đảm tồn tại một họ kiểm thử âm (negative family)
    đúng nhằm gây áp lực lên các lời giải không đặt lại (reset) trạng thái toàn cục/tĩnh
    (global/static state) giữa các test case.

    Họ kiểm thử này mang tính tổng quát, áp dụng cho nhiều bài toán khác nhau. Họ chỉ mô tả
    thuộc tính cần kiểm thử (lặp lại toàn bộ chữ ký tham số (parameter signature), chỉ thay
    đổi phần tải dữ liệu (payload) để kết quả đầu ra khác nhau), tuyệt đối không sử dụng các giá
    trị đặc thù của từng bài toán.

    Đặc tả tất định (deterministic specification) được xem là CHUẨN MỰC (AUTHORITATIVE): nếu
    LLM đã tạo ra một họ kiểm thử có vẻ liên quan đến lỗi nhiễm trạng thái (contamination), thì
    cách xây dựng của nó (thường bị đảo ngược hoặc không chính xác) sẽ BỊ GHI ĐÈ (OVERWRITTEN)
    bằng phiên bản chuẩn (canonical) thay vì được tin cậy. Nguyên nhân là LLM thường thay đổi
    giá trị giới hạn (limit) thay vì thay đổi phần tải dữ liệu (payload), khiến lỗi này bị che giấu.
    """
    if not capability.get("multi_test_case"):
        return plan

    canonical = _canonical_contamination_family()
    replaced = False
    for cat in ("families",):
        kept = []
        for fam in plan.get(cat, []):
            if _is_contamination_family(fam):
                replaced = True  # drop the LLM's version; canonical re-added below
                continue
            kept.append(fam)
        plan[cat] = kept

    plan.setdefault("families", []).append(canonical)
    note = ("[CONTAMINATION] %s canonical cross_testcase_state_contamination family "
            "(multi-test-case format detected)" % ("replaced LLM's" if replaced else "injected"))
    plan.setdefault("_validation_report", {}).setdefault("warnings", []).append(note)
    return plan

_BOUNDARY_POSITIONS = ("min", "max", "degenerate", "extreme_values", "generic")

# Bốn vị trí biên BẮT BUỘC phải có mặt trong kế hoạch. Đo trên 1017_E: các family
# ở vị trí "generic" giết được 0 lời giải sai, còn family "degenerate" và "max"
# giết được 6 lời giải khác nhau. Lời giải sai hầu như không bao giờ hỏng ở giữa
# miền giá trị — chúng hỏng ở rìa và trên cấu trúc bị suy biến.
_REQUIRED_BOUNDARIES = ("min", "max", "degenerate", "extreme_values")

_BOUNDARY_TEMPLATES: dict[str, dict] = {
    "min": {
        "name": "boundary_minimum_size",
        "scale": "min", "priority": "high",
        "purpose": "Mọi biến kích thước ở giá trị hợp lệ NHỎ NHẤT.",
        "structure": (
            "Set every size variable to its smallest legal value at once (not just "
            "one of them). Keep the payload valid and non-trivial for that size. "
            "Do not pad with extra elements."
        ),
        "targets": "off-by-one khi cấu trúc rỗng hoặc chỉ có một phần tử",
        "difficulty": 2,
    },
    "max": {
        "name": "boundary_maximum_size",
        "scale": "max", "priority": "high",
        "purpose": "Mọi biến kích thước ở giá trị hợp lệ LỚN NHẤT.",
        "structure": (
            "Set every size variable to its largest legal value simultaneously, "
            "respecting any aggregate bound (sum of N over test cases). Fill with "
            "randomized valid data, not a repeated constant."
        ),
        "targets": "lời giải quá chậm, tràn bộ nhớ, tràn số khi cộng dồn",
        "difficulty": 5,
    },
    "degenerate": {
        "name": "boundary_degenerate_structure",
        "scale": "max", "priority": "high",
        "purpose": "Cấu trúc bị SUY BIẾN — trường hợp mà lời giải sai hay bỏ sót nhất.",
        "structure": (
            "Collapse the problem's main structure into its degenerate form, then "
            "scale that collapsed shape up toward the maximum legal size. Pick "
            "whichever applies: all N points exactly collinear so the convex hull "
            "is a segment; a tree that is a single path; a graph with no edges; "
            "every value identical; the array already sorted or reverse sorted. "
            "Shape and scale are INDEPENDENT axes and the product of the two is "
            "what catches wrong solutions — a degenerate shape at tiny size "
            "catches almost nothing."
        ),
        "targets": "lời giải giả định cấu trúc ở vị trí tổng quát (general position)",
        "difficulty": 4,
    },
    "extreme_values": {
        "name": "boundary_extreme_values",
        "scale": "any", "priority": "high",
        "purpose": "Kích thước vừa phải nhưng GIÁ TRỊ nằm sát cận.",
        "structure": (
            "Keep sizes moderate but drive every value to its bound: the largest "
            "magnitude allowed, the most negative allowed, and values placed exactly "
            "where an intermediate product or sum would overflow 32 bits. Mix the "
            "extremes within one file rather than using a single repeated extreme."
        ),
        "targets": "tràn số nguyên 32-bit ở tích/tổng trung gian, sai dấu",
        "difficulty": 4,
    },
}




def _boundary_of(fam: dict) -> str:
    pos = str(fam.get("boundary_position", "")).strip().lower()
    return pos if pos in _BOUNDARY_POSITIONS else ""


def ensure_boundary_coverage(plan: dict, capability: dict) -> dict:
    """
    Bảo đảm kế hoạch có đủ bốn vị trí biên bắt buộc, tiêm family còn thiếu.

    Đây là bước TẤT ĐỊNH, cùng mô-thức với `ensure_contamination_family`: prompt
    đã yêu cầu bốn vị trí biên, nhưng không thể trông chờ mô hình luôn tuân thủ —
    và độ phủ biên chính là thứ quyết định bộ test có bắt được lời giải sai không.
    Family được tiêm chỉ mô tả THUỘC TÍNH, không dùng giá trị đặc thù của bài,
    nên áp dụng được cho mọi bài toán.
    """
    report = plan.setdefault("_validation_report", {"removed": [], "warnings": [], "kept": 0})

    # KHÔNG tiêm bù cho kế hoạch đến từ taxonomy.
    #
    # Hai chủ đề `boundary` và `degenerate` đều nằm trong ALWAYS_APPLICABLE, nên
    # LLM đã duyệt HẾT 22 trường hợp của chúng với đề bài và guarantees trước
    # mặt. Một vị trí biên vắng mặt trong kế hoạch chỉ có thể vì:
    #   * LLM kết luận không dựng được  → tiêm vào là ghi đè phán đoán có căn cứ,
    #     và family đó sẽ chết ở validator đúng như nó dự đoán;
    #   * bị `--min-priority` lọc ra    → tiêm vào là VÔ HIỆU HOÁ chính cờ mà
    #     người dùng đặt. Quan sát thật: `by_priority = {high:24, medium:56,
    #     low:3}` với `--min-priority high`, rồi 4 family biên bị tiêm trở lại.
    # Cả hai trường hợp đều không nên tiêm.
    #
    # Nhánh planning tự do thì khác: nó không hề duyệt có hệ thống vị trí biên
    # nào, nên ở đó tiêm bù vẫn là lưới an toàn thật sự.
    # Kiểm tra SỰ TỒN TẠI của khoá, không phải giá trị chân lý: `_taxonomy` là
    # dict rỗng vẫn có nghĩa "kế hoạch này đến từ taxonomy", nhưng `{}` là falsy
    # nên `plan.get(...)` sẽ cho tiêm bù nhầm.
    if "_taxonomy" in plan:
        report.setdefault("warnings", []).append(
            "[BOUNDARY] bỏ qua tiêm bù — taxonomy đã duyệt hết boundary+degenerate"
        )
        return _warn_duplicate_axes(plan, report)

    present = {_boundary_of(f) for f in flatten_families(plan)}
    present |= {f.get("scale") for f in flatten_families(plan)
                if f.get("scale") in ("min", "max")}
    injected: list[str] = []

    for pos in _REQUIRED_BOUNDARIES:
        if pos in present:
            continue
        tpl = dict(_BOUNDARY_TEMPLATES[pos])
        tpl.update({
            "boundary_position": pos,
            "structural_axis": f"boundary:{pos}",
            "target_answer": "",
            "scaling_strategy": "kích thước do vị trí biên quyết định",
            "failure_modes": tpl["targets"],
            "expected_failures": [],
            "expected_discrimination": 0.5,
            "_injected": True,
        })
        plan.setdefault("families", []).append(tpl)
        injected.append(f"{pos} -> {tpl['name']}")

    if injected:
        report.setdefault("warnings", []).append(
            f"[BOUNDARY] kế hoạch tự do thiếu vị trí biên, đã tiêm: {injected}"
        )
    return _warn_duplicate_axes(plan, report)


def _warn_duplicate_axes(plan: dict, report: dict) -> dict:
    """Cảnh báo hai family cùng tấn công một trục — nguyên nhân trực tiếp của
    việc nhiều family cùng bắt đúng một nhóm lời giải sai."""
    seen: dict[str, str] = {}
    for fam in plan.get("families", []):
        axis = (str(fam.get("structural_axis", "")).strip().lower()
                or str(fam.get("taxonomy_key", "")).strip().lower())
        if not axis:
            continue
        if axis in seen:
            report.setdefault("warnings", []).append(
                f"[AXIS] '{fam.get('name')}' trùng trục với '{seen[axis]}' "
                f"— nhiều khả năng đóng góp biên bằng 0"
            )
        else:
            seen[axis] = fam.get("name", "?")

    return plan


def flatten_families(plan: dict) -> list[dict]:
    """Kế hoạch giờ đã phẳng — trả thẳng danh sách families."""
    return plan.get("families", [])



def plan_tests(problem_statement: str, capability: dict, oracle_code: str = "",
               oracle_lang: str = "", constraints: dict | None = None,
               use_taxonomy: bool = True, min_priority: str = "medium") -> dict:
    """
    PROMPT2: Bản đồ năng lực (capability) → kế hoạch kiểm thử gồm 3 danh mục.

    Kiểm định từng họ kiểm thử theo lược đồ DSL và kiểm tra độ bao phủ của không gian đáp án (answer coverage).

    `constraints` (Giai đoạn 0) mang theo các câu "it is guaranteed that ..." đã
    trích nguyên văn. Thiếu chúng, planner hay đẻ ra họ kiểm thử vi phạm chính
    ràng buộc của đề (ví dụ đòi điểm trùng nhau trong khi đề bảo đảm phân biệt);
    validator sẽ chặn mọi đầu vào như vậy và vòng sửa lỗi chạy vô ích cho tới hết
    lượt vì không mã nguồn nào thoả mãn được cả hai bên.
    """
    guarantees = (constraints or {}).get("guarantees") or []
    guarantee_block = (
        "Đề bài BẢO ĐẢM các điều sau. Mọi đầu vào bạn lập kế hoạch PHẢI thoả mãn "
        "chúng — vi phạm thì validator loại và họ kiểm thử đó vô giá trị:\n"
        + "\n".join(f"  - {g}" for g in guarantees)
    ) if guarantees else "(không trích được bảo đảm nào — bám sát phát biểu bài toán)"

    plan = None
    if use_taxonomy:
        # Lập kế hoạch theo phân loại chuẩn: LLM CHỌN từ danh mục cố định 19 chủ
        # đề / 251 trường hợp thay vì tự nghĩ ra family. Độ phủ trở thành số đếm
        # được, và không có family nào nằm ngoài danh mục.
        from .taxonomy_planner import select_cases, cases_to_plan
        selection = select_cases(problem_statement, capability, oracle_code,
                                 oracle_lang, constraints)
        if selection.get("cases"):
            plan = cases_to_plan(selection, min_priority=min_priority)
        # Không có case nào dựng được thì lùi về kế hoạch tự do bên dưới thay vì
        # trả về kế hoạch rỗng.

    if plan is None:
        prompt = render_prompt("judge_planning",
                               problem_statement=problem_statement,
                               analysis_json=json.dumps(capability, ensure_ascii=False, indent=2),
                               oracle_code=oracle_code or "(not provided)",
                               oracle_lang=oracle_lang or "unknown",
                               guarantees=guarantee_block)
        raw = chat_json(prompt)
        # Nhánh dự phòng vẫn trả về ba danh sách cũ — làm phẳng ngay để phần còn
        # lại của pipeline chỉ phải biết một dạng dữ liệu duy nhất.
        plan = {"families": []}
        for key, scale in (("positive_tests", "min"), ("negative_tests", "any"),
                           ("performance_tests", "max")):
            for fam in raw.get(key, []):
                fam.setdefault("theme", "freeform")
                fam.setdefault("case", fam.get("name", ""))
                fam.setdefault("scale", scale)
                fam.setdefault("priority", "medium")
                plan["families"].append(fam)
    plan = validate_test_plan(plan)

    # Bảo đảm có một họ kiểm thử phát hiện lỗi do trạng thái bị lưu lại giữa các test case đối với các bài toán có nhiều test case
    plan = ensure_contamination_family(plan, capability)

    # Bảo đảm đủ bốn vị trí biên (min / max / degenerate / extreme_values)
    plan = ensure_boundary_coverage(plan, capability)

    # Check that all answer values are covered by at least one family
    cov_warns = check_answer_coverage(plan, capability)
    if cov_warns:
        plan["_validation_report"]["warnings"].extend(cov_warns)

    return plan

def save_plan(plan: dict, out_dir: Path) -> None:
    (out_dir / "test_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )

# --------------------------------------------------------------------------- #
# Giai đoạn 3.2 — Bộ biên dịch DSL (DSL compiler)
# --------------------------------------------------------------------------- #

_PROPERTY_KEYWORDS: dict[str, list[str]] = {
    "dense":        ["dense", "complete graph", "all edges", "k_n", "k_v"],
    "sparse":       ["sparse", "tree", "chain", "path graph", "acyclic"],
    "star":         ["star", "hub", "center node", "k_{1,"],
    "chain":        ["chain", "path", "linear", "linked list"],
    "collinear":    ["collinear", "same line", "colinear"],
    "duplicate":    ["duplicate", "equal weight", "all-same", "repeated", "ties"],
    "negative":     ["negative weight", "negative edge", "negative cycle"],
    "bipartite":    ["bipartite", "two-colored", "2-coloring"],
    "sorted":       ["sorted", "monotone", "non-decreasing", "non-increasing"],
    "permutation":  ["permutation", "all distinct", "1..n"],
    "precision":    ["floating point", "precision", "decimal", "epsilon"],
}

def _flat_text(v) -> str:
    """Một trường family → chuỗi. Family pattern ẩn có `targets`/`failure_modes`
    là LIST (['G1','I2',...]); nhét thẳng vào ' '.join sẽ nổ TypeError."""
    if isinstance(v, (list, tuple)):
        return " ".join(_flat_text(x) for x in v)
    return str(v) if v is not None else ""


def _infer_properties(family: dict) -> list[str]:
    """Suy luận các nhãn thuộc tính cấu trúc (structural property tags) từ các trường văn bản của họ kiểm thử."""
    combined = " ".join(_flat_text(family.get(k)) for k in
                        ("structure", "targets", "purpose", "failure_modes")).lower()
    tags = []
    for tag, keywords in _PROPERTY_KEYWORDS.items():
        if any(kw in combined for kw in keywords):
            tags.append(tag)
    return tags

def _build_sweep(nmax: int) -> list[int]:
    """Tạo dãy testcase N (sweep) log-spaced từ 1 tới nmax."""
    import math
    if nmax <= 1:
        return [1]
    res = {1}
    # Log-spaced items up to nmax/2 or so
    for i in range(1, 10):
        val = int(math.exp(i * math.log(max(2, nmax // 2)) / 10))
        if 1 <= val <= nmax:
            res.add(val)
    res.add(max(1, nmax // 2))
    return sorted(list(res))


_SIZE_ROLES = ("size", "count", "length")


def _size_window(capability: dict, nmax: int) -> tuple[int, int]:
    """
    Khoảng kích thước hợp lệ, lấy từ cận THẬT của biến kích thước trong đề.

    Chọn biến kích thước có cận trên lớn nhất làm đại diện, rồi dùng đúng cặp
    (min, max) của nó. Không có dữ liệu thì mới lùi về (1, nmax) — và lúc đó
    phải chấp nhận rủi ro sinh dưới cận dưới.
    """
    bounds = capability.get("_var_bounds") or {}
    sizes = [b for b in bounds.values()
             if str(b.get("role", "")).lower() in _SIZE_ROLES and b.get("max")]
    if sizes:
        primary = max(sizes, key=lambda b: b["max"])
        lo = primary.get("min")
        hi = primary.get("max")
        if isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi:
            return lo, hi
    return 1, max(1, nmax)


def compile_dsl(family: dict, capability: dict) -> dict:
    """
    Chuẩn hóa một họ kiểm thử thành một đặc tả PROMPT3 đầy đủ bằng cách bổ sung
    các ràng buộc được suy luận từ kết quả phân tích năng lực.

    Giai đoạn 3.2 — Bộ biên dịch DSL (DSL Compiler).
    """
    spec = dict(family)
    spec.setdefault("constraints", {})

    # Bổ sung giá trị N_max từ kết quả suy luận ràng buộc
    nmax = capability.get("_inferred_n_max", 1000)
    spec["constraints"]["N_max"] = nmax

    # Cận của TỪNG biến (n, m, q, sum_n, ...) — bottleneck thường không phải chỉ N.
    if var_max := capability.get("_var_max"):
        spec["constraints"]["var_max"] = {k: int(v) for k, v in var_max.items() if v}

    # Bảng cận ĐẦY ĐỦ (cả min lẫn max) của mọi biến, lấy nguyên từ ràng buộc đã
    # trích. Bộ sinh phải dựa vào đây thay vì đoán hay ghi cứng số.
    if bounds := capability.get("_var_bounds"):
        spec["constraints"]["var_bounds"] = {
            k: {"min": b.get("min"), "max": b.get("max")}
            for k, b in bounds.items()
            if b.get("min") is not None or b.get("max") is not None
        }

    # Các cấu hình đa dạng hóa trong nội bộ họ kiểm thử
    if family.get("test_intent") == "problem_specific_hidden":
        # Family pattern ẩn mang một construction TẤT ĐỊNH với tham số cụ thể
        # (n, cấu trúc, seed). Tiêm size_range/size_sweep chung vào đây sẽ ra lệnh
        # cho generator "rút kích thước ngẫu nhiên", mâu thuẫn trực tiếp với công
        # thức. Chỉ giữ var_bounds (đã thêm ở trên) để generator biết cận hợp lệ;
        # mọi chỉ thị kích thước để nguyên trong `structure`/`construction_params`.
        spec["constraints"]["size_directive"] = (
            "Follow the CONSTRUCTION in this spec EXACTLY, using construction_params "
            "for sizes. Do NOT draw the instance size at random and do NOT sweep "
            "sizes — the construction is deterministic. Only var_bounds constrains "
            "the legal range of individual values."
        )
    elif family.get("test_intent") == _CONTAMINATION_INTENT:
        # Kiểm thử lỗi do trạng thái bị lưu lại giữa các test case cần ĐIỀU NGƯỢC LẠI với đa dạng hóa kích thước:
        # lặp lại các chữ ký tham số (parameter signatures) trên các test case liên tiếp,
        # nhưng thay đổi phần tải dữ liệu (payload) và kết quả đầu ra.
        spec["constraints"]["min_subcases"] = 24
        spec["constraints"]["intra_case_correlation"] = "repeat_signature"
        spec["constraints"]["contamination_directive"] = (
            "Group consecutive test cases so that within a group the leading/size parameters "
            "are IDENTICAL but the remaining data differs, forcing different correct answers. "
            "Use several groups; in each group emit one heavy case then cheap same-signature "
            "cases. Do NOT sweep sizes — repetition of the signature is the whole point."
        )
        spec["constraints"].pop("size_range", None)
    elif family.get("scale") != "max":
        # KHOẢNG, không phải MẢNG.
        #
        # Trước đây chỗ này đưa `size_sweep = [1, 2, 8, 25, ..., 50000]` kèm chỉ
        # thị "pick the instance size from size_sweep using TEST_INDEX". Mô hình
        # làm đúng lời dặn — và 13/14 bộ sinh ở lượt chạy thật đều viết
        # `size_sweep[test_index]` hoặc một biến thể của nó. Vì bộ sinh chỉ chạy
        # K lần (K=2 mặc định), chỉ hai phần tử đầu từng được dùng: 9/11 mức,
        # tính cả kích thước cực đại, thành mã chết.
        #
        # Một mảng thì mời gọi lập chỉ số, và có vô số cách lập chỉ số nên không
        # cổng kiểm tra tĩnh nào chặn hết được. Một KHOẢNG thì không có gì để
        # lập chỉ số cả.
        # Cận lấy từ RÀNG BUỘC THẬT của đề, không ghi cứng. Trước đây `lo` cố
        # định bằng 1 trong khi 1017_E yêu cầu n >= 3 — bộ sinh liên tục cho ra
        # n=1 và validator liên tục từ chối, đốt sạch lượt sửa vì một lỗi do
        # chính spec gây ra.
        lo, hi = _size_window(capability, nmax)
        if family.get("scale") == "min":
            # Trường hợp biên nhỏ nhất: kích thước phải NẰM Ở ĐÁY, không phải
            # rút trong toàn miền rồi thiên về đỉnh.
            hi = min(hi, lo + 2)
            spec["constraints"]["size_range"] = {"min": lo, "max": hi}
            spec["constraints"]["size_directive"] = (
                "This case is about the SMALLEST legal instance. Draw the size as "
                "`n = random.randint(N_MIN, N_MIN + 2)` — N_MIN comes from the "
                "statement, never assume 0 or 1. Randomise the VALUES fully even "
                "though the size is pinned."
            )
        elif family.get("scale") == "small":
            # Ngắn nhưng KHÔNG ghim ở cận dưới: lỗi logic bài chuỗi nằm ở cấu trúc
            # nhỏ (độ dài lẻ, ký tự giữa, hai nửa bằng nhau) cần vài độ dài khác
            # nhau để lộ ra, còn "min" chỉ cho N_MIN..N_MIN+2.
            # 12, không phải 8: test mạnh nhất quan sát được trên 1109_B là
            # `uguuguuguugu` (12 ký tự, chu kỳ 3 lặp 4 lần) — trần 8 không dựng nổi.
            hi = min(hi, max(lo + 11, 12))
            spec["constraints"]["size_range"] = {"min": lo, "max": hi}
            # Hạ LUÔN cận trong var_bounds (được truyền vào bộ sinh qua env BOUNDS).
            # Để nguyên thì bộ sinh thấy hai nguồn mâu thuẫn: dựng chuỗi ngắn theo
            # size_range nhưng rút n theo BOUNDS — đo trên 1043_G: s dài 3, n=160523,
            # validator từ chối 5 lần và family bị bỏ.
            for b in (spec["constraints"].get("var_bounds") or {}).values():
                # min=None là "không trích được cận dưới" (1109_B: n có max 5000,
                # min None) — vẫn phải hạ cận trên, nếu không BOUNDS lại cho n tới 5000.
                if b.get("max") is not None and b["max"] > hi \
                        and (b.get("min") is None or b["min"] <= hi):
                    b["max"] = hi
            spec["constraints"]["size_directive"] = (
                "This case is about SHORT instances with a tight structure. Draw the "
                "size as `n = random.randint(N_MIN, N_MAX)` using the small size_range "
                "given — never push toward a large size. Choose the structure first "
                "(parity of the length, which position differs, which alphabet), then "
                "build the instance of that size. Vary the structure across runs."
            )
        else:
            spec["constraints"]["size_range"] = {"min": lo, "max": hi}
            # Mã mẫu KHÔNG chứa số nào cả — chỉ tên hằng. Mọi số cứng trong mẫu
            # đều bị copy nguyên văn, kể cả khi nó là số dẫn xuất như hi*2//3;
            # dùng tên hằng thì mọi phép rút buộc phải quy về cận đã khai báo,
            # và kiểm tra được bằng mắt lẫn bằng máy.
            spec["constraints"]["size_directive"] = (
                "Draw the instance size at RANDOM on every run — never derive it "
                "from TEST_INDEX, which seeds the RNG and nothing else. Cover the "
                "WHOLE legal range but weight the draw toward the top, because "
                "small instances rarely separate a correct solution from a wrong "
                "one. Use exactly this pattern, with NO numeric literals:\n"
                "    if random.random() < 0.7:\n"
                "        n = random.randint(N_MIN + (N_MAX - N_MIN) * 2 // 3, N_MAX)\n"
                "    else:\n"
                "        n = random.randint(N_MIN, N_MAX)\n"
                "Both branches must remain reachable; N_MIN must stay possible."
            )
        if capability.get("multi_test_case"):
            spec["constraints"]["min_subcases"] = 15
        else:
            # Bài single-test KHÔNG có trường T, nên đòi ">= 15 sub-testcase" là
            # bất khả thi và mâu thuẫn với chính prompt tổng hợp ("in đúng MỘT
            # testcase mỗi tệp"). Với dạng này, toàn bộ đa dạng đến từ việc mỗi
            # tệp là một instance khác nhau.
            spec["constraints"]["single_testcase_per_file"] = True
            spec["constraints"]["cross_file_size_directive"] = (
                "This problem has ONE testcase per file. Do not print a testcase "
                "counter and do not loop. Draw the instance size at random from "
                "size_range on every run and randomize all values within the file."
            )
    else:
        # performance: nhắm thẳng vào bộ tham số làm oracle tốn nhiều việc nhất
        stress = (capability.get("complexity_expectations") or {}).get("stress_target") or {}
        spec["constraints"]["target_size"] = stress or "N_max, maximal density"

    # Bảo đảm của đề là ràng buộc CỨNG của mọi input — validator kiểm đúng các câu
    # này, nên bộ sinh phải biết chúng. Thiếu chúng, family "khác một ký tự gần
    # biên" trên bài chỉ nhận palindrome sinh ra chuỗi không đối xứng và bị bỏ.
    if guarantees := capability.get("_guarantees"):
        spec["constraints"]["problem_guarantees"] = list(guarantees)
        spec["constraints"]["guarantee_directive"] = (
            "Every generated input MUST satisfy ALL problem_guarantees, whatever the "
            "family structure says. If the structure seems to conflict with a "
            "guarantee, realise the structure WITHIN the guarantee (e.g. apply a change "
            "symmetrically so a palindrome stays a palindrome) instead of breaking it."
        )

    # Chuỗi dựng theo CẤU TRÚC (lặp khối, ghép nửa, lồng nhau) hiếm khi ra đúng một
    # độ dài rút trước. Bộ sinh rút n rồi dựng s riêng thì lệch vài ký tự — đo trên
    # 1043_G: s=136610 với n=136611, s=75933 với n=75935. Buộc tính n TỪ chuỗi.
    if family.get("theme") == "strings":
        spec["constraints"]["string_length_directive"] = (
            "Build the string FIRST, then derive every length field from it "
            "(n = len(s)). Never draw n and build the string separately. If the "
            "construction overshoots the legal maximum, trim or rebuild so that "
            "len(s) stays within var_bounds while keeping the structure."
        )

    # Bổ sung mục tiêu độ phức tạp kỳ vọng
    if cx := capability.get("complexity_expectations"):
        spec["constraints"].setdefault("complexity_target", cx.get("expected", ""))
        # Ngân sách + các lớp phải TLE, kèm số phép toán ước lượng để bộ sinh
        # biết phải đẩy kích thước tới đâu mới thật sự loại được lời giải chậm.
        # Chỉ có ý nghĩa với family hiệu năng — family positive/negative không cần.
        if family.get("scale") == "max" and (tle := cx.get("tle")):
            spec["constraints"]["must_tle"] = [
                {"class": t["label"], "est_ops": t.get("est_ops_str", ""), "why": t.get("reason", "")}
                for t in tle
            ]
        if family.get("scale") == "max" and (budget := cx.get("budget_ops")):
            spec["constraints"]["op_budget"] = f"{budget:.2e} (TL={cx.get('time_limit_s')}s)"

    # Bổ sung các gợi ý về áp lực từ ràng buộc
    if cp := capability.get("constraint_pressure"):
        spec["constraints"].setdefault("precision_risk", cp.get("precision", "none"))
        spec["constraints"].setdefault("recursion_risk", cp.get("recursion", "unknown"))

    # Dịch vị trí biên thành CHỈ THỊ CỤ THỂ cho bộ sinh. Chỉ ghi "boundary_position:
    # degenerate" vào spec là chưa đủ — bộ sinh sẽ vẫn cho ra một instance nhỏ,
    # tổng quát. Phải nói rõ nó phải làm gì, và với "max" thì đưa thẳng bộ tham số
    # đã tính từ bước suy luận độ phức tạp.
    if pos := str(family.get("boundary_position", "")).strip().lower():
        spec["constraints"]["boundary_position"] = pos
        cx = capability.get("complexity_expectations") or {}
        directives = {
            "min": ("Set EVERY size variable to its smallest legal value at the same "
                    "time. Do not leave any dimension at a comfortable middle value."),
            "max": ("Set EVERY size variable to its largest legal value at the same "
                    f"time, respecting aggregate bounds. Target: {cx.get('stress_target') or 'N_max'}. "
                    "Fill with randomized valid data, never a repeated constant."),
            # Hình dạng và quy mô là HAI TRỤC ĐỘC LẬP, và tổ hợp mạnh nhất là
            # suy biến NHÂN kích thước tối đa. Đo được: family collinear ở 14,7 MB
            # bắt được 3 lời giải sai (trong đó 2 lời giải Python bị TLE) mà không
            # family nào khác bắt nổi; cũng cấu trúc collinear đó ở 560 B bắt được
            # 0. Bản chỉ thị trước của tôi ghi "giữ kích thước vừa phải" và làm
            # recall tụt từ 0.737 xuống 0.421.
            "degenerate": ("COLLAPSE the problem's main structure: all points collinear, "
                           "hull degenerating to a segment, tree that is a single path, "
                           "graph with no edges, every value identical, array already "
                           "sorted. Then SCALE THAT COLLAPSED SHAPE UP toward the "
                           f"maximum legal size ({cx.get('stress_target') or 'N_max'}). "
                           "A degenerate shape at tiny size catches almost nothing; the "
                           "same shape at full scale also catches solutions that are too "
                           "slow on adversarial input. Keep the collapse EXACT at scale — "
                           "e.g. all N points exactly collinear, not approximately."),
            "extreme_values": ("Keep sizes moderate but drive VALUES to their bounds: "
                               "largest magnitude, most negative, and values placed so "
                               "an intermediate product or sum would overflow 32 bits. "
                               "Mix several extremes inside one file."),
            "generic": "No boundary constraint; rely on randomization for diversity.",
        }
        if pos in directives:
            spec["constraints"]["boundary_directive"] = directives[pos]
        # Cả "max" LẪN "degenerate" đều nhắm tới kích thước tối đa: cái sau là
        # cấu trúc suy biến Ở QUY MÔ, tổ hợp bắt được nhiều lời giải sai nhất.
        if pos in ("max", "degenerate") and (stress := cx.get("stress_target")):
            spec["constraints"]["target_size"] = stress
        if pos == "min":
            # Ở biên nhỏ nhất, quét kích thước là vô nghĩa và còn phản tác dụng.
            spec["constraints"].pop("size_range", None)
            spec["constraints"].pop("size_directive", None)
            spec["constraints"]["min_subcases"] = min(
                spec["constraints"].get("min_subcases", 1) or 1, 3)

    # Trục ngẫu nhiên hoá do chính trường hợp taxonomy khai báo — đây là thứ
    # buộc mỗi case phải sinh ra K tệp khác nhau thay vì lặp lại một instance.
    if rnd := family.get("randomization"):
        spec["constraints"]["randomization_directive"] = rnd
    if sc := family.get("scale"):
        spec["constraints"]["scale"] = sc
        if sc == "max" and (st := (capability.get("complexity_expectations") or {}).get("stress_target")):
            spec["constraints"]["target_size"] = st

    # Suy luận các thuộc tính cấu trúc và bổ sung hệ phân loại (taxonomy)
    inferred = _infer_properties(spec)
    taxonomy = capability.get("structural_taxonomy", [])
    spec["properties"] = list(dict.fromkeys(inferred + taxonomy))  # dedupe, order preserved

    # Đảm bảo mức độ khó đã được thiết lập
    spec.setdefault("difficulty", 3)

    return spec