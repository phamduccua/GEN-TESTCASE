"""
Giai đoạn 0.4 — Kế hoạch pattern ẩn đặc thù bài toán (Problem-specific hidden).

Chạy NGAY SAU khi validator được dựng, vì prompt cần đọc validator như nguồn
"hợp lệ" có thẩm quyền. Sinh ra các family test mà điểm gãy đến từ LOGIC RIÊNG của
bài — bất biến, luật phá hoà, thuật toán dự kiến — chứ không phải test biên/lớn/suy
biến chung chung mà taxonomy đã phủ.

Tên mọi family đã có được truyền vào prompt để mô hình KHÔNG sinh lại cái đã có.
"""

from __future__ import annotations

import re

from .llm import render_prompt, chat_text, extract_json_array

# Nhãn để compile_dsl nhận ra family loại này và GIỮ NGUYÊN construction thay vì
# tiêm size_range/size_sweep chung (xem planning.compile_dsl).
HIDDEN_INTENT = "problem_specific_hidden"

_KILL_TO_PRIORITY = {"high": "high", "medium": "medium", "low": "low"}
_MAX_FAILURE_MODES = {"TLE", "MLE", "OVERFLOW"}


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return s[:40] or "pattern"


def _scale_of(entry: dict) -> str:
    """
    Quy mô cho family. Family ẩn mang construction tất định với tham số cụ thể,
    nên quy mô ở đây chỉ để compile_dsl biết đây là ca lớn (max) hay không —
    KHÔNG dùng để bịa kích thước, vì construction đã ghi rõ.
    """
    fm = str(entry.get("failure_mode", "")).upper()
    variant = str((entry.get("scale") or {}).get("variant", "")).lower()
    if variant == "maximal" or any(m in fm for m in _MAX_FAILURE_MODES):
        return "max"
    return "any"


def _to_family(entry: dict, order: int) -> dict:
    """Một mục pattern ẩn (HP*) → một family test đúng dạng pipeline."""
    hp_id = str(entry.get("id") or f"HP{order + 1:02d}")
    pname = entry.get("pattern_name") or hp_id
    case = _slug(pname)

    # purpose gom niềm tin bị nhắm + vì sao random bỏ lọt → chính là lý do tồn tại
    # của family; structure là công thức dựng tất định.
    purpose = str(entry.get("targeted_belief") or pname).strip()
    if why := entry.get("why_random_misses_it"):
        purpose += f"\nWhy a random test misses it: {why}"

    fam: dict = {
        "name": f"hidden_{hp_id}_{case}",
        "theme": "problem_specific",          # thư mục riêng: bench_out/<ID>/problem_specific/
        "case": case,
        "taxonomy_key": f"problem_specific.{case}",
        "scale": _scale_of(entry),
        "priority": _KILL_TO_PRIORITY.get(str(entry.get("kill_probability", "")).lower(), "medium"),
        "purpose": purpose,
        "structure": str(entry.get("construction") or "").strip(),
        "test_intent": HIDDEN_INTENT,
        # Metadata đưa nguyên vào spec để prompt sinh generator nhìn thấy — nó
        # được serialize toàn bộ trong synthesize_family.
        "failure_mode": entry.get("failure_mode", ""),
        "validator_trace": entry.get("validator_trace", ""),
        "ground_truth_source": entry.get("ground_truth_source", "oracle"),
        "assumption_risk": entry.get("assumption_risk", "low"),
        "targets": entry.get("targets", []),
        "constraints": {
            "construction_params": (entry.get("scale") or {}).get("params") or {},
            "follow_construction_exactly": True,
        },
        # Để sắp xếp ổn định; priority số của prompt (1 = cao nhất).
        "_priority_rank": entry.get("priority", order + 1),
    }
    return fam


def plan_hidden_patterns(problem_statement: str, constraints: dict | None,
                         oracle_code: str, validator_code: str,
                         existing_names: list[str],
                         verbose: bool = False) -> list[dict]:
    """
    Trả về danh sách family cho category "problem-specific hidden".

    `existing_names` là tên mọi family đã có trong test_plan; truyền vào prompt để
    tránh trùng lặp. Prompt tự quyết số lượng (thường 4–12); nếu bài ít pattern ẩn
    thì trả ít, có thể rỗng — đó là hành vi đúng, không phải lỗi.
    """
    import json as _json

    constraints_txt = _json.dumps(constraints or {}, ensure_ascii=False, indent=2)
    existing_block = ("\n".join(f"  - {n}" for n in existing_names)
                      if existing_names else "  (none)")

    prompt = render_prompt(
        "problem_specific_hidden",
        problem_statement=problem_statement,
        constraints=constraints_txt,
        oracle_solution=oracle_code or "(not provided)",
        validator_code=validator_code or "(no validator built)",
        existing_plan=existing_block,
    )

    try:
        text = chat_text(prompt)
    except Exception as e:
        if verbose:
            print(f"  [hidden] LLM lỗi, bỏ qua category này: {type(e).__name__}: {e}")
        return []

    entries = extract_json_array(text)
    if not entries:
        if verbose:
            print("  [hidden] không trích được mảng JSON pattern — bỏ qua")
        return []

    # Chống trùng lần hai ở phía code: nếu tên/slug đã tồn tại thì loại. Prompt đã
    # được yêu cầu tránh trùng, nhưng đây là lưới dự phòng rẻ.
    seen = {str(n).lower() for n in existing_names}
    families: list[dict] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or not entry.get("construction"):
            continue
        fam = _to_family(entry, i)
        if fam["name"].lower() in seen or fam["case"] in {
                s.rsplit(".", 1)[-1] for s in seen}:
            continue
        seen.add(fam["name"].lower())
        families.append(fam)

    families.sort(key=lambda f: f.get("_priority_rank", 99))
    return families
