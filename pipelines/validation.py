"""
Giai đoạn 0 — Tầng kiểm định (Validation layer).

sanity_check()    — kiểm tra nhanh trước validator (rỗng, kích thước, NaN/Inf).
validate_inputs() — chạy validator testlib (C++) trên NHIỀU input, biên dịch một lần.

Input được kiểm định NGUYÊN VĂN như generator in ra, không chuẩn hoá khoảng
trắng: validator testlib đọc chặt từng dấu cách/xuống dòng, và file được lưu
phải đúng là file đã qua validator.
"""

import re

from .execution import run_testlib

MAX_INPUT_BYTES = 200_000_000  # 200 MB
VALIDATOR_CPU_S = 10.0
VALIDATOR_MEMORY_KB = 1024 * 1024


def sanity_check(raw: str) -> str | None:
    """Lý do input hỏng hiển nhiên (trước khi tốn một lần chạy validator), hoặc None."""
    if not raw.strip():
        return "the generator produced empty output"
    if len(raw.encode("utf-8", errors="replace")) > MAX_INPUT_BYTES:
        return f"generated input too large (>{MAX_INPUT_BYTES // 1_000_000} MB)"
    if re.search(r"\b(nan|inf|-inf)\b", raw, re.IGNORECASE):
        return "generated input contains an invalid float token (nan/inf)"
    if "\r" in raw:
        return "generated input contains '\\r' — use '\\n' line endings only"
    return None


def validate_inputs(validator_code: str, inputs: list[str]) -> list[tuple[bool, str]]:
    """
    (hợp lệ?, thông báo) cho từng input. Validator rỗng → chấp nhận tất cả.
    Ném RuntimeError nếu chính validator không biên dịch được.
    """
    if not inputs:
        return []
    if not validator_code.strip():
        return [(True, "")] * len(inputs)
    res = run_testlib(validator_code, stdins=inputs, cpu_time_limit=VALIDATOR_CPU_S,
                      memory_limit_kb=VALIDATOR_MEMORY_KB)
    if not res["compile_ok"]:
        raise RuntimeError(f"validator failed to compile:\n{res['compile_output'][:2000]}")
    out = []
    for r in res["results"]:
        msg = (r.get("stderr") or r.get("stdout") or "").strip()
        if r.get("status") == "Time Limit Exceeded":
            msg = f"validator ran longer than {VALIDATOR_CPU_S}s"
        out.append((bool(r.get("ok")), msg[:800]))
    return out
