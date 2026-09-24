"""
Giai đoạn 0 — Thực thi Oracle (Oracle execution).

Bao bọc (wrap) judge_client để cung cấp các hàm:

- run_oracle() — thực thi lời giải tham chiếu (reference solution) đúng.
- run_solver() — thực thi một lời giải (solver) và trả về một từ điển kết quả (result dict).
"""

import sys
import os

# judge_client.py is one level up from pipeline/
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

# Chọn máy chấm bằng BIẾN MÔI TRƯỜNG, không phải sửa code.
#
#   USE_LOCAL_JUDGE=1  → container Docker cục bộ (local_judge.py). Không mạng,
#                        không trần 15s/512MB của PTIT, biên dịch MỘT lần cho cả
#                        loạt test. Cần chạy container trước:
#                            docker build -t tcgen-judge ./docker
#                            docker run -d --name tcgen-judge --network none --memory 4g tcgen-judge
#   (mặc định)         → Judge0 từ xa (judge_client.py).
#
# Hai module cùng phơi ra một API nên mọi thứ phía trên không phải biết đang dùng
# cái nào.
if os.getenv("USE_LOCAL_JUDGE", "0") == "1":
    from local_judge import run_solution, run_batch, LANG, BATCH_MAX  # noqa: F401
else:
    from judge_client import run_solution, run_batch, LANG, BATCH_MAX  # noqa: F401

def run_oracle(solution_code: str, language_id: int, test_input: str) -> dict:
    """
    Thực thi lời giải tham chiếu (oracle) trên test_input.

    Trả về cùng một từ điển (dict) như judge_client.run_solution:

    {
        stdout,
        stderr,
        status,
        ok,
        time,
        memory
    }

    """
    return run_solution(solution_code, language_id, test_input)

def run_solver(code: str, language_id: int, test_input: str,
               label: str = "unknown",
               cpu_time_limit: float | None = None,
               memory_limit_kb: int | None = None) -> dict:
    """
    Thực thi một solver bất kỳ và gắn nhãn (label) tương ứng cho nó.

    Trả về:

    {
        label,
        stdout,
        status,
        ok,
        time,
        memory
    }

    """
    kwargs = {}
    if cpu_time_limit is not None:
        kwargs["cpu_time_limit"] = cpu_time_limit
    if memory_limit_kb is not None:
        kwargs["memory_limit_kb"] = memory_limit_kb
    result = run_solution(code, language_id, test_input, **kwargs)
    result["label"] = label
    return result
