"""
Giai đoạn 5 — Đánh giá đa bộ giải (Multi-Solver Evaluation).

Với một trường hợp kiểm thử (test case) được sinh ra và đầu ra oracle tương ứng,
đánh giá trường hợp kiểm thử đó trên một tập các bộ giải và tính toán
các chỉ số chất lượng.

Các chỉ số:
  kill_rate           — tỷ lệ các bộ giải sai bị loại bởi trường hợp kiểm thử này
  solver_disagreement — tỷ lệ các cặp bộ giải tạo ra đầu ra khác nhau
  uniqueness_score    — chỉ số giữ chỗ (placeholder) (Giai đoạn 7 sẽ bổ sung dấu vân tay cấu trúc (structural fingerprints))

Định dạng của tập bộ giải:
  [
    {"code": "...", "language_id": 71, "label": "brute_force"},
    {"code": "...", "language_id": 54, "label": "greedy_wrong"},
    ...
  ]
"""

from __future__ import annotations
import json
from pathlib import Path
from .execution import run_solver

# --------------------------------------------------------------------------- #
# Tính toán các chỉ số
# --------------------------------------------------------------------------- #

def _outputs_match(a: str, b: str) -> bool:
    return a.strip() == b.strip()

def compute_metrics(oracle_output: str, solver_results: list[dict]) -> dict:
    """
    Tính toán các chỉ số chất lượng của trường hợp kiểm thử dựa trên đầu ra của oracle
    và kết quả từ các bộ giải.

    Giá trị trả về:
      kill_rate           float  tỷ lệ các bộ giải bị loại (đầu ra sai so với oracle)
      solver_disagreement float  tỷ lệ các cặp bộ giải có đầu ra không khớp nhau
      killed              list   danh sách nhãn của các bộ giải bị loại
      errors              list   danh sách nhãn của các bộ giải gặp lỗi hoặc vượt quá giới hạn thời gian (TLE)
    """
    if not solver_results:
        return {
            "kill_rate": 0.0,
            "solver_disagreement": 0.0,
            "killed": [],
            "errors": [],
            "uniqueness_score": 0.0,
        }

    killed = []
    errors = []
    for r in solver_results:
        label = r.get("label", "?")
        if not r.get("ok", False):
            errors.append(label)
            killed.append(label)
        elif not _outputs_match(r.get("stdout", ""), oracle_output):
            killed.append(label)

    kill_rate = len(killed) / len(solver_results)

    # Pairwise disagreement
    outputs = [r.get("stdout", "").strip() for r in solver_results]
    n = len(outputs)
    if n < 2:
        disagreement = 0.0
    else:
        pairs = n * (n - 1) // 2
        diffs = sum(
            1 for i in range(n) for j in range(i + 1, n)
            if outputs[i] != outputs[j]
        )
        disagreement = diffs / pairs

    return {
        "kill_rate": round(kill_rate, 4),
        "solver_disagreement": round(disagreement, 4),
        "killed": killed,
        "errors": errors,
        "uniqueness_score": 0.0,  # Phase 7
    }

# --------------------------------------------------------------------------- #
# Đánh giá đầy đủ một trường hợp kiểm thử
# --------------------------------------------------------------------------- #

def evaluate_testcase(
    test_input: str,
    oracle_output: str,
    solver_pool: list[dict],
) -> dict:
    """
    Thực thi test_input trên tất cả các bộ giải và tính toán các chỉ số.

    Trả về {metrics, solver_results}.
    """
    if not solver_pool:
        return {"metrics": compute_metrics(oracle_output, []), "solver_results": []}

    solver_results = []
    for solver in solver_pool:
        result = run_solver(
            code=solver["code"],
            language_id=solver["language_id"],
            test_input=test_input,
            label=solver.get("label", "unknown"),
        )
        solver_results.append(result)

    metrics = compute_metrics(oracle_output, solver_results)
    return {"metrics": metrics, "solver_results": solver_results}


def evaluate_testcase_multi(
        inputs: list[str],
        oracle_outputs: list[str],
        solver_pool: list[dict],
) -> dict:
    """
    Thực thi các đầu vào trên tất cả các bộ giải. Một bộ giải được coi là
    bị loại nếu nó thất bại trên BẤT KỲ đầu vào nào.
    """
    if not solver_pool or not inputs:
        return {"metrics": compute_metrics("", []), "solver_results": []}

    overall_results = {}
    for solver in solver_pool:
        overall_results[solver.get("label", "unknown")] = {"label": solver.get("label", "unknown"), "ok": True,
                                                           "stdout": ""}

    for test_input, oracle_output in zip(inputs, oracle_outputs):
        for solver in solver_pool:
            label = solver.get("label", "unknown")
            if not overall_results[label]["ok"]:
                continue

            result = run_solver(
                code=solver["code"],
                language_id=solver["language_id"],
                test_input=test_input,
                label=label,
            )

            if not result.get("ok", False) or not _outputs_match(result.get("stdout", ""), oracle_output):
                overall_results[label]["ok"] = False
                overall_results[label]["stdout"] = result.get("stdout", "")
            else:
                overall_results[label]["stdout"] = result.get("stdout", "")

    killed = [label for label, res in overall_results.items() if not res["ok"]]
    kill_rate = len(killed) / len(solver_pool) if solver_pool else 0.0

    metrics = {
        "kill_rate": round(kill_rate, 4),
        "solver_disagreement": 0.0,
        "killed": killed,
        "errors": killed,
        "uniqueness_score": 0.0,
    }

    return {"metrics": metrics, "solver_results": list(overall_results.values())}

def save_evaluation(eval_result: dict, family_dir: Path) -> None:
    """Lưu kết quả đánh giá cùng với các tạo phẩm (artefacts) của trường hợp kiểm thử."""
    path = family_dir / "_evaluation.json"
    path.write_text(
        json.dumps(eval_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )