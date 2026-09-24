"""
Giai đoạn 4 — Tổng hợp Bộ sinh (Generator Synthesis).

- synthesize_family() — PROMPT3: đặc tả họ kiểm thử → mã nguồn của bộ sinh (generator) và bộ kiểm định (validator).
- run_generator() — thực thi bộ sinh trong môi trường hộp cát (sandbox), trả về đầu ra chuẩn (stdout).

Giai đoạn 4.3 — Tự kiểm định (Self-audit):

- Prompt family_synthesis yêu cầu mô hình giải thích các bảo đảm về tính hợp lệ (validity guarantees) trong trường validity_guarantee.
Thông tin này được lưu cùng với từng trường hợp kiểm thử (testcase).

Giai đoạn 0.3 — Hộp cát cho Bộ sinh (Generator sandbox):

- Bộ sinh KHÔNG còn chạy local. Nó được gửi lên Judge0 (cùng máy chấm với oracle
  và bài nộp) để cách ly hoàn toàn: mã do LLM sinh không đụng được vào file, mạng,
  hay biến môi trường của máy chủ pipeline. Đổi lại là mỗi lần sinh tốn một vòng
  khứ hồi HTTP thay vì vài mili-giây local.
"""

import re
import json
from pathlib import Path
from .llm import chat_json, render_prompt
from .validation import ensure_entrypoint
from .execution import run_solution, LANG

# Trần THẬT của máy chấm mba.ptit.edu.vn: cpu_time_limit <= 15s, memory <= 512000 KB.
# Vượt trần thì Judge0 TỪ CHỐI submission (HTTP 422) chứ không phải chạy rồi TLE —
# tức generator hỏng 100%, không sinh được test nào. judge_client._clamp_limits kẹp
# lại lần cuối, nhưng đặt đúng ngay từ đây để con số trong log khớp thực tế.
GENERATOR_TIMEOUT_DEFAULT = 15  # seconds — bằng trần máy chấm
GENERATOR_TIMEOUT_PERF = 15     # seconds — không thể xin hơn 15s
STDOUT_SIZE_LIMIT = 200_000_000  # 200 MB
ORACLE_PROMPT_LIMIT = 6000      # chars

# Bộ nhớ cấp cho bộ sinh trên Judge0. Generator dựng cấu trúc lớn (đồ thị dày,
# 10^5 điểm) nên cần rộng hơn mặc định 64MB — nhưng KHÔNG vượt 512000 KB.
GENERATOR_MEMORY_KB = 512_000

# Judge0 KHÔNG có trường biến môi trường, và stdout được ferry qua base64/HTTP với
# trần kích thước — file lớn có thể bị CẮT CỤT âm thầm, làm expected_output sai mà
# không báo gì. Preamble dưới đây (a) nạp TEST_INDEX/BOUNDS/SIZE_RANGE vào
# os.environ trước khi generator chạy, và (b) đếm số byte generator thực sự ghi ra
# stdout rồi in mốc đó ra stderr lúc kết thúc. So mốc này với số byte NHẬN được cho
# phép phát hiện cắt cụt và BÁO LỖI TO thay vì âm thầm sinh dữ liệu hỏng.
_GEN_MARKER = "__GEN_BYTES__="
_GEN_INSTRUMENT = '''
import sys as _sys, atexit as _atexit
class _CountOut:
    def __init__(self, real):
        self._real = real
        self.n = 0
    def write(self, s):
        self.n += len(s.encode("utf-8", "replace"))
        return self._real.write(s)
    def flush(self):
        return self._real.flush()
    def __getattr__(self, k):
        return getattr(self._real, k)
_sys.stdout = _CountOut(_sys.stdout)
@_atexit.register
def _emit_gen_bytes():
    try:
        _sys.stderr.write("\\n__GEN_BYTES__=%d\\n" % _sys.stdout.n)
        _sys.stderr.flush()
    except Exception:
        pass
'''


def _env_preamble(env: dict | None) -> str:
    """Nạp các biến môi trường thành os.environ trước khi generator chạy (Judge0
    không có trường env). Giá trị là chuỗi nên {v!r} cho ra literal Python hợp lệ."""
    lines = ["import os as _os"]
    for k, v in (env or {}).items():
        lines.append(f"_os.environ[{str(k)!r}] = {str(v)!r}")
    return "\n".join(lines) + "\n"

def run_generator(generator_code: str, timeout: int = GENERATOR_TIMEOUT_DEFAULT, env: dict = None) -> str:
    """
    Thực thi bộ sinh (generator) TRÊN JUDGE0 và trả về stdout.

    Cách ly hoàn toàn: mã do LLM sinh chạy trong hộp cát của máy chấm, không đụng
    được file/mạng/env của máy chủ pipeline. Biến TEST_INDEX/BOUNDS/SIZE_RANGE được
    nạp qua preamble (Judge0 không có trường env).

    BÁO LỖI TO khi Judge0 cắt cụt output lớn: generator tự đếm số byte ghi ra và in
    mốc ra stderr; nếu số byte NHẬN được ít hơn thì raise thay vì trả về dữ liệu
    thiếu — file input thiếu sẽ cho expected_output sai và làm hỏng cả benchmark.

    Giữ nguyên định dạng thông báo lỗi ("exited with code" + traceback) để
    `_error_signature`/`_is_python_traceback` ở main.py phân loại đúng.
    """
    body = ensure_entrypoint(generator_code)
    full = _env_preamble(env) + _GEN_INSTRUMENT + "\n" + body

    res = run_solution(full, LANG["python"], "",
                       cpu_time_limit=float(timeout),
                       memory_limit_kb=GENERATOR_MEMORY_KB,
                       timeout=int(timeout) + 30)

    status = res.get("status", "Unknown")
    stderr = res.get("stderr", "") or ""

    if status.startswith("Time Limit"):
        raise RuntimeError(f"Generator timed out after {timeout}s (Judge0)")

    if not res.get("ok", False):
        # stderr chứa traceback Python với "line N" → _error_signature phân biệt
        # được các crash khác dòng; cụm "exited with code" giữ để _is_python_traceback
        # nhận đúng đây là generator crash chứ không phải validator từ chối.
        raise RuntimeError(
            f"Generator exited with code ({status}):\n{stderr[:500]}"
        )

    stdout = res.get("stdout", "")

    # Chốt chống cắt cụt: mốc byte do generator tự in ra stderr phải khớp số byte
    # stdout nhận được. Thiếu mốc = generator không kết thúc bình thường; nhận ít
    # hơn = Judge0 đã cắt output.
    m = re.search(r"__GEN_BYTES__=(\d+)", stderr)
    if m is None:
        raise RuntimeError(
            "Generator finished without the end marker — output may be incomplete "
            f"(Judge0 status: {status}).\nstderr: {stderr[:300]}"
        )
    expected = int(m.group(1))
    got = len(stdout.encode("utf-8", errors="replace"))
    if got + 8 < expected:          # dung sai 8 byte cho chênh lệch newline
        raise RuntimeError(
            f"Generator output TRUNCATED by Judge0: nhận {got} byte trong {expected} "
            f"byte generator đã ghi. File input lớn vượt trần stdout của máy chấm — "
            f"KHÔNG dùng được vì thiếu dữ liệu sẽ làm expected_output sai."
        )

    if not stdout.strip():
        # Chỉ báo "stdout rỗng" thì mô hình sinh lại gần như y hệt: đo trên 1109_B,
        # 9 lượt sửa liên tiếp đều ra 0 byte. Nói rõ các nguyên nhân thường gặp.
        raise RuntimeError(
            f"Generator produced EMPTY stdout (0 bytes) and exited normally — the "
            f"program finished without ever printing the input. Common causes: "
            f"(1) the print sits inside a branch or loop that never runs, e.g. a "
            f"`while` that searches for a construction satisfying every constraint "
            f"and gives up silently; (2) a construction whose length cannot fit in "
            f"SIZE_RANGE, so the code skips printing; (3) an entry function defined "
            f"but never called; (4) `return`/`sys.exit()` before printing. Build the "
            f"instance DIRECTLY (no rejection loop without a fallback), clamp its "
            f"size into the legal range, and ALWAYS print exactly one input.\n"
            f"stderr: {stderr[:300]}\n"
            f"--- code (first 400 chars) ---\n{generator_code[:400]}"
        )

    if got > STDOUT_SIZE_LIMIT:
        raise RuntimeError(
            f"Generator stdout exceeds {STDOUT_SIZE_LIMIT // 1_000_000} MB limit"
        )

    return stdout

def synthesize_family(problem_statement: str, family_spec: dict, oracle_code: str = "", oracle_lang: str = "") -> dict:
    """
    PROMPT3: Đặc tả của một họ kiểm thử → {generator_code, validator_code, validity_guarantee}.

    Trường validity_guarantee là kết quả tự kiểm định (self-audit) do mô hình sinh ra (Giai đoạn 4.3).
    """
    if len(oracle_code) > ORACLE_PROMPT_LIMIT:
        oracle_code = oracle_code[:ORACLE_PROMPT_LIMIT] + "\n...[TRUNCATED]"

    previous_error = family_spec.pop("_previous_error", "")

    prompt = render_prompt("family_synthesis",
                           problem_statement=problem_statement,
                           family_spec=json.dumps(family_spec, ensure_ascii=False, indent=2),
                           oracle_code=oracle_code or "(not provided)",
                           oracle_lang=oracle_lang or "unknown",
                           previous_error=f"\n===============================================================\nCRITICAL: FIX PREVIOUS ERROR\n===============================================================\nYour previous generator code failed with this error:\n\n{previous_error}\n\nYou MUST analyze this error and modify your generator code to fix it.\n" if previous_error else "")
    result = chat_json(prompt)

    result["generator_code"] = result.get("generator_code", "")
    # validator_code không còn được LLM sinh ra; thay vào đó được xây dựng theo cách tất định (deterministically) bởi validator_builder.
    result.pop("validator_code", None)

    return result

def save_synthesis_multi(gen_result: dict, family_dir: Path,
                         spec: dict, inputs: list[str], outputs: list[str]) -> None:
    """Lưu trữ bền vững (persist) tất cả các hiện vật (artefacts) của một họ kiểm thử đã được sinh."""
    family_dir.mkdir(parents=True, exist_ok=True)
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        # newline="": giữ nguyên "\n" — mặc định Windows ghi "\r\n", và input()
        # của Python trong container Linux sẽ giữ lại "\r" (xem run_dataset_tests).
        (family_dir / f"input_{i}.txt").write_text(inp, encoding="utf-8", newline="")
        (family_dir / f"output_{i}.txt").write_text(out, encoding="utf-8", newline="")

    gen_code = gen_result.get("generator_code", "")
    if gen_code:
        (family_dir / "_generator.py").write_text(gen_code, encoding="utf-8")

    audit = {
        "family_spec": spec,
        "family_name": gen_result.get("family_name", spec.get("name", "")),
        "generator_strategy": gen_result.get("generator_strategy", ""),
        "validity_guarantee": gen_result.get("validity_guarantee", ""),
    }
    (family_dir / "_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )