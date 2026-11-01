"""
Giai đoạn 2b — Lập kế hoạch theo phân loại chuẩn (taxonomy-driven planning).

Thay cho việc để LLM tự nghĩ ra các họ kiểm thử, ở đây nó CHỌN từ một danh mục
cố định 19 chủ đề / 251 trường hợp. Ba lợi ích:

  * không bịa được — mọi mã trường hợp đều đối chiếu ngược với taxonomy.py,
    thứ gì không khớp bị loại và ghi vào báo cáo thay vì lọt qua im lặng;
  * độ phủ trở thành số đếm được — "bài này khớp 6 chủ đề, 34 trường hợp",
    thay vì "LLM nghĩ ra được 8 family";
  * bỏ hẳn ba nhãn positive/negative/performance. Đo trên dữ liệu thật, chúng
    không dự báo được family nào bắt được lời giải sai; thay bằng `scale`
    (max/min/any) và `priority` — hai chiều đo được là có tác dụng.
"""

from __future__ import annotations

import json

from .llm import chat_json, render_prompt
from .taxonomy import (
    ALWAYS_APPLICABLE, THEMES, VALID_PRIORITIES, VALID_SCALES,
    all_case_keys, case_title, default_scale,
)

# Thứ tự ưu tiên khi phải cắt bớt. Đo được trên bài thật: family ở mức ưu tiên
# thấp (đầu vào ngẫu nhiên, cỡ trung bình) bắt được 0 lời giải sai, trong khi
# family suy biến và cực đại bắt được 6 — nên cắt phải cắt từ đuôi.
_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


def _slug(theme: str, case: str) -> str:
    return f"{theme}_{case}"[:60]


def _targets_for(case: dict) -> str:
    """
    `targets` không bao giờ được rỗng — family thiếu nó từng bị xoá im lặng.

    Khi LLM bỏ trống, dựng lại từ siêu dữ liệu của trường hợp thay vì mất family.
    """
    if case["targets"]:
        return case["targets"]
    scale_note = {"max": "ở kích thước cực đại", "min": "ở instance nhỏ nhất",
                  "any": ""}.get(case["scale"], "")
    return (f"lời giải cài đặt sai ở tình huống {case['theme']}.{case['case']} "
            f"({case['title']}) {scale_note}").strip()


def _randomization_for(case: dict) -> str:
    """Trục ngẫu nhiên hoá không được rỗng — nếu không bộ sinh sẽ hardcode."""
    if case["randomization"]:
        return case["randomization"]
    return ("kích thước trong khoảng hợp lệ, toàn bộ giá trị cụ thể, và thứ tự "
            "phát ra; giữ nguyên tính chất mà trường hợp này mô tả")


def select_themes(problem_statement: str, oracle_code: str, oracle_lang: str,
                  constraints: dict | None) -> tuple[list[str], list[dict]]:
    """
    Pha A — sàng lọc: bài này thuộc những chủ đề nào trong 19 chủ đề?

    Một lời gọi, 19 câu hỏi có/không. Rẻ và dễ cho mô hình.
    """
    theme_list = "\n".join(
        f"  {t:14} {d['title']}"
        + ("   [LUÔN ÁP DỤNG]" if t in ALWAYS_APPLICABLE else "")
        + f"\n                 áp dụng khi: {d['when']}"
        for t, d in THEMES.items()
    )
    try:
        raw = chat_json(render_prompt(
            "taxonomy_themes",
            theme_list=theme_list,
            problem_statement=problem_statement,
            oracle_code=oracle_code or "(not provided)",
            oracle_lang=oracle_lang or "unknown",
            input_format=(constraints or {}).get("input_format") or "(không rõ)",
        ), temperature=0.0)
    except Exception:
        # Hỏng thì vẫn còn các chủ đề luôn áp dụng — kém hơn nhưng không rỗng.
        return sorted(ALWAYS_APPLICABLE), []

    # Cùng phòng hờ như expand_theme: LLM có thể trả thẳng mảng thay vì {"themes": [...]}.
    decisions = raw if isinstance(raw, list) else (raw.get("themes") or raw.get("data") or [])
    decisions = [t for t in decisions if isinstance(t, dict)]
    on = {str(t.get("theme", "")).strip() for t in decisions if t.get("applies")}
    on = (on & set(THEMES)) | set(ALWAYS_APPLICABLE)
    return sorted(on), decisions


def expand_theme(theme: str, problem_statement: str, capability: dict,
                 oracle_code: str, oracle_lang: str,
                 guarantee_block: str) -> tuple[list[dict], list[dict]]:
    """
    Pha B — với MỘT chủ đề, duyệt hết mọi trường hợp của nó.

    Tách theo chủ đề là bắt buộc chứ không phải tối ưu vặt: gộp cả 251 trường hợp
    vào một lời gọi thì gpt-4o-mini chỉ trả về 5 mục cho 97 trường hợp cần duyệt.
    Mỗi chủ đề có 6–32 trường hợp, vừa sức một lời gọi, và các chủ đề chạy song song.
    """
    data = THEMES[theme]
    cases = data["cases"]
    case_list = "\n".join(f"  {code:26} {title:44} (mặc định: {cat})"
                          for code, title, cat in cases)
    valid = {c[0] for c in cases}

    try:
        raw = chat_json(render_prompt(
            "taxonomy_cases",
            theme_title=f"{theme} — {data['title']}",
            case_count=str(len(cases)),
            case_list=case_list,
            guarantees=guarantee_block,
            problem_statement=problem_statement,
            analysis_json=json.dumps(capability, ensure_ascii=False, indent=2),
            oracle_code=oracle_code or "(not provided)",
            oracle_lang=oracle_lang or "unknown",
        ), temperature=0.2)
    except Exception:
        return [], []

    out: list[dict] = []
    # Các case LLM đã XEM XÉT và kết luận KHÔNG dựng được. Trước đây bị vứt im
    # lặng; giữ lại vì đây là phán đoán có căn cứ (đã đọc đề + guarantees), và
    # bước tiêm bù family biên phải tôn trọng nó thay vì ghi đè.
    rejected: list[dict] = []
    # LLM đôi khi trả thẳng MẢNG case thay vì {"cases": [...]} (1090_J, 16/10/2026:
    # AttributeError 'list'.get làm cả bài thành generation_failed) → chấp nhận cả hai.
    items = raw if isinstance(raw, list) else (raw.get("cases") or raw.get("data") or [])
    for item in items:
        if not isinstance(item, dict):
            continue
        code = str(item.get("case", "")).strip()
        if code not in valid:
            continue
        if not item.get("buildable"):
            rejected.append({"key": f"{theme}.{code}",
                             "reason": str(item.get("reason", "")).strip()[:200]})
            continue
        scale = str(item.get("scale", "")).strip().lower()
        if scale not in VALID_SCALES:
            scale = default_scale(theme, code)
        prio = str(item.get("priority", "")).strip().lower()
        if prio not in VALID_PRIORITIES:
            prio = "medium"
        out.append({
            "key": f"{theme}.{code}", "theme": theme, "case": code,
            "title": case_title(theme, code),
            "scale": scale, "priority": prio,
            "structure": str(item.get("structure", "")).strip(),
            "targets": str(item.get("targets", "")).strip(),
            "randomization": str(item.get("randomization", "")).strip(),
            "target_answer": str(item.get("target_answer", "")).strip(),
            "reason": str(item.get("reason", "")).strip(),
        })
    return out, rejected


def select_cases(problem_statement: str, capability: dict, oracle_code: str = "",
                 oracle_lang: str = "", constraints: dict | None = None,
                 workers: int = 4) -> dict:
    """
    Hai pha: sàng chủ đề, rồi mở rộng từng chủ đề đã chọn thành các trường hợp.

    Trả về {themes, cases, report}. Không bao giờ ném exception.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    guarantees = (constraints or {}).get("guarantees") or []
    guarantee_block = ("\n".join(f"  - {g}" for g in guarantees)
                       if guarantees else "(không trích được bảo đảm nào)")

    themes_on, decisions = select_themes(problem_statement, oracle_code,
                                         oracle_lang, constraints)

    # Mỗi luồng chạy trong bản sao ngữ cảnh của bên gọi — giữ đích ghi token (llm.py).
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as ex:
        batches = list(ex.map(
            lambda t: ctx.copy().run(expand_theme, t, problem_statement, capability,
                                     oracle_code, oracle_lang, guarantee_block),
            themes_on))

    valid_keys = all_case_keys()
    kept = [c for ok, _ in batches for c in ok if c["key"] in valid_keys]
    rejected = [r for _, bad in batches for r in bad]

    # Khử trùng: cùng một mã case xuất hiện hai lần thì giữ bản ưu tiên cao hơn.
    by_key: dict[str, dict] = {}
    for c in sorted(kept, key=lambda c: _PRIORITY_RANK[c["priority"]]):
        by_key.setdefault(c["key"], c)
    kept = list(by_key.values())

    considered = sum(len(THEMES[t]["cases"]) for t in themes_on)

    return {
        "themes": themes_on,
        "theme_decisions": decisions,
        "cases": kept,
        "report": {
            "themes_selected": len(themes_on),
            "themes_total": len(THEMES),
            "cases_considered": considered,     # tổng số case của các chủ đề đã chọn
            "cases_kept": len(kept),
            "cases_rejected": len(rejected),
            # Danh sách mã case LLM đã xem và loại — dùng để KHÔNG tiêm bù đè lên.
            "rejected_keys": sorted(r["key"] for r in rejected),
            "rejected_detail": rejected,
            "buildable_rate": round(len(kept) / considered, 3) if considered else 0.0,
            "by_priority": {p: sum(1 for c in kept if c["priority"] == p)
                            for p in VALID_PRIORITIES},
            "by_scale": {sc: sum(1 for x in kept if x["scale"] == sc)
                         for sc in VALID_SCALES},
            "by_theme": {t: sum(1 for c in kept if c["theme"] == t)
                         for t in sorted({c["theme"] for c in kept})},
        },
    }


def cases_to_plan(selection: dict, max_families: int = 0,
                  min_priority: str = "low") -> dict:
    """
    Trường hợp đã chọn → kế hoạch PHẲNG: một danh sách `families`, không còn
    chia positive/negative/performance.

    Ba nhãn cũ đã bị bỏ vì chúng không dự báo được gì (đo được: nhóm `negative`
    chứa cả family 18 MB bắt 2 lời giải lẫn family 3 KB bắt 0), và vì việc cắt
    trần theo từng nhãn đã cắt mất `geometry.collinear` — case duy nhất bắt được
    3 lời giải — để nhường chỗ cho ba family `combination.*` vô dụng.

    Thứ tự: ưu tiên cao trước, trong cùng mức thì XOAY VÒNG qua các chủ đề nên
    một trần cắt không bao giờ lấy trọn một chủ đề rồi bỏ hết chủ đề khác.
    """
    cutoff = _PRIORITY_RANK.get(min_priority, 2)
    cases = [c for c in selection.get("cases", [])
             if _PRIORITY_RANK[c["priority"]] <= cutoff]
    cases.sort(key=lambda c: (_PRIORITY_RANK[c["priority"]], c["theme"], c["key"]))

    rotated: list[dict] = []
    remaining = list(cases)
    while remaining:
        seen: set[tuple] = set()
        rest: list[dict] = []
        for c in remaining:
            slot = (_PRIORITY_RANK[c["priority"]], c["theme"])
            if slot in seen:
                rest.append(c)
            else:
                seen.add(slot)
                rotated.append(c)
        remaining = rest

    if max_families:
        rotated = rotated[:max_families]

    families = [{
        "name": _slug(c["theme"], c["case"]),
        "theme": c["theme"],
        "case": c["case"],
        "taxonomy_key": c["key"],
        "priority": c["priority"],
        "scale": c["scale"],
        "purpose": f"[{c['theme']}] {c['title']} — {c['reason']}"[:300],
        "structure": c["structure"] or c["title"],
        "targets": _targets_for(c),
        "randomization": _randomization_for(c),
        "target_answer": c["target_answer"],
        "difficulty": {"high": 5, "medium": 3, "low": 2}[c["priority"]],
        "expected_discrimination": {"high": 0.7, "medium": 0.4, "low": 0.15}[c["priority"]],
    } for c in rotated]

    return {
        "families": families,
        "_taxonomy": {**selection.get("report", {}),
                      "themes": selection.get("themes", []),
                      "min_priority": min_priority,
                      "families_planned": len(families)},
    }
