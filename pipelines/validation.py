"""
Giai đoạn 0 — Tầng kiểm định (Validation layer).

sanity_check() — thực hiện các kiểm tra tiền kiểm định (pre-validator) nhanh (kích thước, NaN/Inf, UTF-8, ký tự kết thúc dòng).
validate_input() — thực thi mã bộ kiểm định (validator) do LLM sinh ra trên dữ liệu đầu vào.
ensure_entrypoint() — tự động bổ sung lời gọi hàm còn thiếu vào mã của bộ sinh (generator) hoặc bộ kiểm định (validator).
"""

import re
import ast

# --------------------------------------------------------------------------- #
# Giai đoạn 0.5 — Kiểm tra hợp lý (Sanity checks)
# --------------------------------------------------------------------------- #

MAX_INPUT_BYTES = 200_000_000  # 20 MB

def sanity_check(raw: str) -> None:
    """
    Thực hiện các phép kiểm tra nhanh trước khi chuyển dữ liệu đầu vào cho bộ kiểm định (validator) hoặc bộ chấm (judge).

    Phát sinh RuntimeError kèm theo nguyên nhân cụ thể nếu xảy ra bất kỳ lỗi nào.
    """
    if not raw.strip():
        raise RuntimeError("Generator produced empty output")

    if len(raw.encode("utf-8", errors="replace")) > MAX_INPUT_BYTES:
        raise RuntimeError(f"Generated input too large (>{MAX_INPUT_BYTES // 1_000_000} MB)")

    # Try encoding as UTF-8 to catch malformed bytes
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError as e:
        raise RuntimeError(f"Malformed UTF-8 in generated input: {e}") from e

    # Check for invalid float tokens
    if re.search(r'\b(nan|inf|-inf)\b', raw, re.IGNORECASE):
        raise RuntimeError("Generated input contains invalid float token (nan/inf)")

    # Warn on mixed line endings (CRLF vs LF) — normalize silently
    # (not a hard error, but worth noting in logs)

def normalize_input(raw: str) -> str:
    """Normalize line endings and strip trailing whitespace on each line."""
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    lines = [line.rstrip() for line in lines]
    return "\n".join(lines) + "\n"

# --------------------------------------------------------------------------- #
# Giai đoạn 0 — Chèn điểm vào chương trình (Entrypoint injection)
# --------------------------------------------------------------------------- #

def _no_required_args(func_node) -> bool:
    args = func_node.args
    n_required = len(args.args) - len(args.defaults)
    if args.args and args.args[0].arg in ("self", "cls"):
        n_required = max(0, n_required - 1)
    return n_required == 0

def ensure_entrypoint(code: str) -> str:
    """
    Nếu mã nguồn định nghĩa các hàm nhưng không có lời gọi ở mức cao nhất (top-level),
    hãy tự động chèn một lời gọi.

    Thứ tự ưu tiên:
    `generate` > `main` > `solve` > `run` > hàm đầu tiên không có tham số.

    Bỏ qua nếu đã tồn tại khối bảo vệ `__main__` (chương trình đã tự gọi điểm vào).
    """
    if "__name__" in code and "__main__" in code:
        return code

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    top_funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_funcs[node.name] = node

    if not top_funcs:
        return code

    preferred = ("generate", "main", "solve", "run")
    candidate = next(
        (n for n in preferred if n in top_funcs and _no_required_args(top_funcs[n])),
        None,
    )
    if candidate is None:
        candidate = next(
            (n for n, node in top_funcs.items() if _no_required_args(node)),
            None,
        )
    if candidate is None:
        return code  # every function has required args — can't auto-call

    call_pat = re.compile(rf"^\s*{re.escape(candidate)}\s*\(", re.MULTILINE)
    if call_pat.search(code):
        return code

    return code + f"\n\n{candidate}()\n"

# --------------------------------------------------------------------------- #
# Giai đoạn 0.4 — Thực thi Bộ kiểm định (Validator execution)
# --------------------------------------------------------------------------- #

def validate_input(validator_code: str, generated_input: str,
                   timeout: int = 10) -> None:
    """
    Thực thi `validator_code` TRÊN JUDGE0 với `generated_input` đưa vào stdin.

    Phát sinh `RuntimeError` nếu bộ kiểm định từ chối dữ liệu đầu vào (không AC).
    Không làm gì nếu `validator_code` rỗng.

    Chạy trên Judge0 (không còn subprocess local) để cách ly mã do LLM sinh. Máy
    chấm trả AC khi validator thoát 0 (chấp nhận); mọi trạng thái khác — validator
    thoát khác 0 (từ chối) hay lỗi chạy — đều coi là input KHÔNG hợp lệ, đúng như
    hành vi cũ dựa trên returncode.
    """
    if not validator_code.strip():
        return

    from .execution import run_solution, LANG
    code = ensure_entrypoint(validator_code)
    res = run_solution(code, LANG["python"], generated_input,
                       cpu_time_limit=float(timeout),
                       memory_limit_kb=256 * 1024,
                       timeout=int(timeout) + 30)

    if not res.get("ok", False):
        detail = ((res.get("stdout", "") or "") + (res.get("stderr", "") or "")).strip()[:800]
        status = res.get("status", "Unknown")
        raise RuntimeError(
            f"VALIDATOR FAILED (Judge0: {status}) with this message:\n{detail}\n\n"
            f"Your generator produced input that violates a constraint.\n"
            f"Fix the generator to satisfy ALL constraints stated in the problem.\n\n"
            f"--- First 10 lines of input ---\n"
            f"{chr(10).join(generated_input.splitlines()[:10])}"
        )

