"""
Giai đoạn 0.3 — Validator Agent (testlib, có giám sát).

LLM đọc đề, liệt kê ràng buộc, viết validator C++ dùng testlib
(`registerValidation` + `inf.readInt(lo, hi)` / `readSpace` / `readEoln` /
`readEof`). Giám sát: validator ĐÚNG phải chấp nhận mọi test mẫu của đề. Lỗi
biên dịch hay từ chối test mẫu được phản hồi lại (kèm test mẫu và thông báo của
testlib) để LLM tự sửa — hội thoại giữ [nhiệm vụ, câu trả lời trước, phản hồi].

Giới hạn đã biết: giám sát bằng mẫu chỉ bắt được validator quá CHẶT; validator
quá LỎNG (bỏ sót ràng buộc) thì không phát hiện tự động được.
"""

from pipelines.llm import chat_messages, extract_tag, render_prompt
from pipelines.execution import run_testlib

MAX_ITERS = 4
VALIDATOR_CPU_S = 10.0


def _extract_sample_inputs(problem_statement: str, constraints: dict | None = None) -> list[str]:
    """
    Lấy các dữ liệu đầu vào mẫu để giám sát bộ kiểm định.

    Ưu tiên dùng lại kết quả trích xuất ràng buộc ở Giai đoạn 0 (đã có sẵn
    `sample_inputs`); chỉ gọi LLM thêm một lần nữa khi chưa có.
    """
    if constraints:
        samples = constraints.get("sample_inputs") or []
        if isinstance(samples, list) and any(str(s).strip() for s in samples):
            return [_as_file(s) for s in samples if str(s).strip()]

    try:
        from .analysis import extract_constraints
        samples = extract_constraints(problem_statement).get("sample_inputs", [])
        if isinstance(samples, list):
            return [_as_file(s) for s in samples if str(s).strip()]
    except Exception as e:
        print(f"  [sample extraction] LLM failed: {e}")

    return []


def _as_file(sample) -> str:
    """Test mẫu như một FILE input thật: bỏ dấu cách cuối dòng, kết thúc bằng '\\n'.
    Validator testlib đòi đúng từng ký tự trắng nên không được để lọt '\\r' hay
    thiếu dòng trống cuối."""
    lines = str(sample).replace("\r\n", "\n").strip("\n").split("\n")
    return "\n".join(line.rstrip() for line in lines) + "\n"


def _format_samples(samples: list[str]) -> str:
    if not samples:
        return "(the statement has no samples)"
    return "\n".join(f"Sample {i + 1}:\n```\n{s}```" for i, s in enumerate(samples))


def check_validator(code: str, samples: list[str]) -> str | None:
    """None nếu validator đạt; ngược lại là phản hồi (tiếng Anh) gửi lại cho LLM."""
    res = run_testlib(code, stdins=samples or [""], cpu_time_limit=VALIDATOR_CPU_S)
    if not res["compile_ok"]:
        return f"The validator failed to COMPILE:\n{res['compile_output'][:3000]}"
    if not samples:
        return None                        # chỉ kiểm được việc biên dịch
    # Báo MỌI mẫu bị từ chối cùng lúc: chỉ báo mẫu đầu tiên thì LLM sửa cho mẫu 1
    # lại làm hỏng mẫu 2 và dao động qua các vòng.
    rejected = [(i, r) for i, r in enumerate(res["results"]) if not r.get("ok")]
    if not rejected:
        return None
    parts = [f"The validator REJECTED {len(rejected)} of {len(samples)} sample inputs, "
             "which are valid by definition."]
    for i, r in rejected:
        parts.append(f"Sample input {i + 1}:\n```\n{samples[i][:1500]}```\n"
                     f"Validator verdict: {r.get('status')}\n"
                     f"Validator message:\n{(r.get('stderr') or '').strip()[:1500]}")
    parts.append("Find why the validator is too strict or reads the layout wrongly, and fix it so "
                 "that it accepts ALL samples at once. Remember: in registerValidation mode testlib "
                 "is strict — readInt/readToken never skip whitespace, so every space and newline "
                 "must be consumed explicitly with readSpace()/readEoln().")
    return "\n".join(parts)


def build_validator(capability: dict, problem_statement: str, verbose: bool = False,
                    constraints: dict | None = None) -> str:
    """
    Sinh + sửa validator testlib tới khi chấp nhận mọi test mẫu.
    Trả về mã nguồn C++, hoặc chuỗi rỗng nếu thất bại.
    """
    samples = _extract_sample_inputs(problem_statement, constraints)
    task = render_prompt("validator_build", problem_statement=problem_statement,
                         sample_inputs=_format_samples(samples), previous_error="")
    messages = [{"role": "user", "content": task}]
    feedback = ""
    for it in range(1, MAX_ITERS + 1):
        try:
            resp = chat_messages(messages)
        except Exception as e:
            if verbose:
                print(f"  [validator LLM error] {e}")
            return ""
        code = extract_tag(resp, "validator_cpp")
        if not code:
            feedback = "Your answer has no <validator_cpp> block. Output the full source inside it."
        else:
            feedback = check_validator(code, samples) or ""
            if not feedback:
                if verbose:
                    note = (f"chấp nhận {len(samples)} test mẫu" if samples
                            else "chỉ kiểm được biên dịch — đề không có test mẫu")
                    print(f"  [validator] ĐẠT ở vòng {it} ({note})")
                return code
        if verbose:
            print(f"  [validator {it}/{MAX_ITERS}] chưa đạt: {feedback.splitlines()[0][:150]}")
        # Phản tư: LLM thấy lại bài của mình + phản hồi. Chỉ giữ lượt gần nhất để
        # hội thoại không phình theo số vòng.
        messages = [messages[0], {"role": "assistant", "content": resp},
                    {"role": "user", "content": feedback + "\n\nAnswer again in the same format."}]

    if verbose:
        print("  [validator] Không dựng được validator đúng sau các vòng sửa")
    return ""
