"""
Giai đoạn 0.3 — Bộ xây dựng Bộ kiểm định (Validator Builder) (dựa trên LLM với cơ chế giám sát).

Xây dựng một tập lệnh (script) kiểm định bằng Python từ phát biểu bài toán.

Quá trình này được giám sát thông qua việc kiểm thử trên các dữ liệu mẫu (sample inputs) được trích xuất từ phát biểu bài toán.
"""

import json
from pipelines.llm import chat_json, render_prompt
from pipelines.validation import ensure_entrypoint


def _extract_sample_inputs(problem_statement: str, constraints: dict | None = None) -> list[str]:
    """
    Lấy các dữ liệu đầu vào mẫu để giám sát bộ kiểm định.

    Ưu tiên dùng lại kết quả trích xuất ràng buộc ở Giai đoạn 0 (đã có sẵn
    `sample_inputs`); chỉ gọi LLM thêm một lần nữa khi chưa có.
    """
    if constraints:
        samples = constraints.get("sample_inputs") or []
        if isinstance(samples, list) and any(str(s).strip() for s in samples):
            return [str(s).strip() for s in samples if str(s).strip()]

    try:
        from .analysis import extract_constraints
        samples = extract_constraints(problem_statement).get("sample_inputs", [])
        if isinstance(samples, list):
            return [str(s).strip() for s in samples if str(s).strip()]
    except Exception as e:
        print(f"  [sample extraction] LLM failed: {e}")

    return []


def build_validator(capability: dict, problem_statement: str, verbose: bool = False,
                    constraints: dict | None = None) -> str:
    """
    Xây dựng một bộ kiểm định (validator) bằng Python sử dụng LLM, được giám sát thông qua các dữ liệu đầu vào mẫu (sample inputs).
    Trả về chuỗi mã nguồn (source code) hoặc chuỗi rỗng nếu quá trình xây dựng thất bại.
    """
    samples = _extract_sample_inputs(problem_statement, constraints)

    error_context = ""
    max_repair = 3

    for attempt in range(max_repair + 1):
        prompt = render_prompt(
            "validator_build",
            problem_statement=problem_statement,
            sample_inputs=json.dumps(samples, indent=2) if samples else "[]",
            previous_error=error_context
        )

        try:
            result = chat_json(prompt)
        except Exception as e:
            if verbose: print(f"  [validator LLM error] {e}")
            return ""

        code = result.get("validator_code", "")
        code = ensure_entrypoint(code)

        if not samples:
            if verbose: print("  [validator] Built successfully (no samples to verify against)")
            return code

        # Supervise with samples — chạy trên Judge0 để cách ly, thống nhất với
        # validate_input. Validator ĐÚNG phải AC (thoát 0) trên mọi test mẫu.
        from pipelines.execution import run_solution, LANG
        all_passed = True
        for i, sample in enumerate(samples):
            if not sample.strip(): continue
            res = run_solution(code, LANG["python"], sample,
                               cpu_time_limit=5.0, memory_limit_kb=256 * 1024,
                               timeout=35)
            if not res.get("ok", False):
                all_passed = False
                detail = ((res.get("stdout", "") or "") + (res.get("stderr", "") or "")).strip()[:500]
                error_context = (
                    f"VALIDATOR FAILED on Sample Input {i + 1}!\n"
                    f"Sample Input:\n{sample[:200]}\n...\n\n"
                    f"Error Output:\n{detail}\n\n"
                    f"Fix your validator code to correctly accept the sample inputs."
                )
                if verbose: print(f"  [validator repair {attempt + 1}/{max_repair}] Failed on sample {i + 1}")
                break

        if all_passed:
            if verbose: print(f"  [validator] LLM generation successful (passed {len(samples)} samples)")
            return code

    if verbose: print("  [validator] Failed to build correct validator after repairs")
    return ""