"""
Giai đoạn 0 — Thực thi trên máy chấm CỤC BỘ (local_judge.py, container Docker).

Không còn gọi máy chấm qua API (Judge0): mọi thứ — oracle, bài nộp, generator và
validator testlib — chạy trong container `tcgen-judge` trên máy này. Chuẩn bị:

    docker build -t tcgen-judge ./docker
    docker run -d --name tcgen-judge --network none --memory 4g tcgen-judge

Cung cấp:

- run_oracle()   — thực thi lời giải tham chiếu (reference solution) đúng.
- run_solver()   — thực thi một lời giải (solver), gắn nhãn vào kết quả.
- run_testlib()  — chạy generator/validator testlib (C++) N lần, biên dịch MỘT lần.
"""

import sys
from pathlib import Path

# local_judge.py nằm ở thư mục cha của pipelines/
sys.path.insert(0, str(Path(__file__).parent.parent))

from local_judge import run_solution, run_batch, run_program_batch, LANG, BATCH_MAX  # noqa: F401,E402


def run_oracle(solution_code: str, language_id: int, test_input: str) -> dict:
    """
    Thực thi lời giải tham chiếu (oracle) trên test_input.

    Trả về {stdout, stderr, status, ok, time, memory}.
    """
    return run_solution(solution_code, language_id, test_input)


def run_oracle_batch(solution_code: str, language_id: int, inputs: list[str]) -> list[dict]:
    """Oracle trên NHIỀU input — biên dịch một lần. Kết quả cùng thứ tự với `inputs`."""
    return run_batch(solution_code, language_id, inputs)


def run_solver(code: str, language_id: int, test_input: str,
               label: str = "unknown",
               cpu_time_limit: float | None = None,
               memory_limit_kb: int | None = None) -> dict:
    """
    Thực thi một solver bất kỳ và gắn nhãn (label) tương ứng cho nó.

    Trả về {label, stdout, status, ok, time, memory}.
    """
    kwargs = {}
    if cpu_time_limit is not None:
        kwargs["cpu_time_limit"] = cpu_time_limit
    if memory_limit_kb is not None:
        kwargs["memory_limit_kb"] = memory_limit_kb
    result = run_solution(code, language_id, test_input, **kwargs)
    result["label"] = label
    return result


def run_testlib(source: str, stdins: list[str] | None = None,
                args_list: list[list[str]] | None = None,
                cpu_time_limit: float = 15.0,
                memory_limit_kb: int = 1_024_000) -> dict:
    """
    Chạy một chương trình testlib (C++) N lần trong container — generator nhận
    `args_list` (lệnh cmd), validator nhận `stdins`.

    Trả {"compile_ok", "compile_output", "results": [...]}.
    """
    return run_program_batch(source, "cpp", stdins=stdins, args_list=args_list,
                             cpu_time_limit=cpu_time_limit,
                             memory_limit_kb=memory_limit_kb)
