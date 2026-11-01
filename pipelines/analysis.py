"""
**Giai đoạn 1 — Bộ máy phân tích năng lực (Capability Analysis Engine).**

Phân tích phát biểu bài toán để xây dựng một bản đồ tri thức có cấu trúc (structured knowledge map), bao gồm:

* các thuật toán / cấu trúc dữ liệu cần thiết;
* không gian nghiệm (solution space);
* các rủi ro trong quá trình cài đặt;
* kỳ vọng về độ phức tạp;
* các chiều kiểm thử (test dimensions).

Đồng thời triển khai:

Giai đoạn 1.3 — Chuẩn hóa tri thức (Knowledge normalization) (phân loại chuẩn (canonical taxonomy) của các thuật toán)

Giai đoạn 1.4 — Suy luận ràng buộc (Constraint inference) (suy ra kỳ vọng về độ phức tạp từ các cận của (N))
"""

import json
import re
from pathlib import Path
from .llm import chat_json, render_prompt
from .complexity import infer_complexity_llm

# --------------------------------------------------------------------------- #
# Giai đoạn 1.3 — Bản thể học thuật toán (Algorithm ontology)
# --------------------------------------------------------------------------- #

_ONTOLOGY: dict[str, str] = {
    # MST
    "minimum spanning tree": "graph.mst",
    "mst": "graph.mst",
    "kruskal": "graph.mst",
    "kruskal's": "graph.mst",
    "prim": "graph.mst",
    "prim's": "graph.mst",
    "borůvka": "graph.mst",
    # Shortest path
    "dijkstra": "graph.shortest_path",
    "bellman-ford": "graph.shortest_path",
    "floyd-warshall": "graph.shortest_path",
    "spfa": "graph.shortest_path",
    # Traversal
    "bfs": "graph.traversal",
    "dfs": "graph.traversal",
    "breadth-first": "graph.traversal",
    "depth-first": "graph.traversal",
    # DP
    "dynamic programming": "dp.general",
    "dp": "dp.general",
    "knapsack": "dp.knapsack",
    "lis": "dp.lis",
    "lcs": "dp.lcs",
    "bitmask dp": "dp.bitmask",
    # Tree
    "segment tree": "ds.segment_tree",
    "fenwick tree": "ds.fenwick",
    "binary indexed tree": "ds.fenwick",
    "trie": "ds.trie",
    "dsu": "ds.dsu",
    "union find": "ds.dsu",
    "disjoint set": "ds.dsu",
    "sparse table": "ds.sparse_table",
    # Sorting / searching
    "binary search": "algo.binary_search",
    "merge sort": "algo.sort",
    "quicksort": "algo.sort",
    "two pointers": "algo.two_pointers",
    "sliding window": "algo.sliding_window",
    # Geometry
    "convex hull": "geometry.convex_hull",
    "computational geometry": "geometry.general",
    "euclidean distance": "geometry.euclidean",
    "euclidean mst": "geometry.mst",
    # Greedy
    "greedy": "algo.greedy",
    # Number theory
    "gcd": "math.gcd",
    "lcm": "math.lcm",
    "prime": "math.primes",
    "sieve": "math.sieve",
}

def normalize_algorithms(raw_list: list[str]) -> list[str]:
    """Ánh xạ các tên thuật toán thô (raw algorithm names) sang các nhãn chuẩn (canonical tags).
    Các thuật toán không xác định (unknown) được giữ nguyên như ban đầu."""
    result = []
    seen: set[str] = set()
    for item in raw_list:
        lower = item.lower().strip()
        canonical = _ONTOLOGY.get(lower, item)
        if canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result

# --------------------------------------------------------------------------- #
# Giai đoạn 1.4 — Suy luận ràng buộc (Constraint inference)
# --------------------------------------------------------------------------- #

# Kỳ vọng độ phức tạp KHÔNG còn được suy ra từ bảng ngưỡng N_max fix cứng.
# Nó được suy luận từ chính ORACLE (đọc bằng LLM → công thức ký hiệu) rồi định
# lượng bằng Python — xem pipelines/complexity.py. Bảng cũ vẫn còn ở đó dưới
# dạng `fallback_from_table` và chỉ chạy khi tầng LLM thất bại.

_BOUND_CLEAN = str.maketrans({"⋅": "*", "·": "*", "×": "*", "−": "-", " ": "", ",": ""})


def parse_bound(text) -> int | None:
    """
    Cận ký hiệu trong đề → số nguyên. Trả về None nếu là cận SYMBOLIC.

    Đề bài viết cận đủ kiểu: "3", "10^5", "2*10^5", "5 ⋅ 10^5", "1e9". Cận
    symbolic ("N", "N-1", "") thì không quy về số được và phải trả None chứ
    không được đoán bừa — đoán sai một cận là sinh ra test vi phạm ràng buộc.
    """
    s = str(text or "").strip().translate(_BOUND_CLEAN)
    if not s:
        return None
    s = s.replace("^", "**")
    if not re.fullmatch(r"[-+0-9*.eE()]+", s):
        return None                      # còn chữ cái ⇒ symbolic
    try:
        val = eval(s, {"__builtins__": {}}, {})   # noqa: S307 — đã lọc ký tự
        return int(val)
    except Exception:
        return None


def variable_bounds(constraints: dict | None,
                    complexity: dict | None = None) -> dict[str, dict]:
    """
    {tên biến: {"min": int|None, "max": int|None, "role": str}} từ ràng buộc đã trích.

    Cận DƯỚI cũng quan trọng ngang cận trên. Trước đây `compile_dsl` ghi cứng
    `min = 1`, trong khi 1017_E yêu cầu `n >= 3` — bộ sinh liên tục cho ra n=1
    và validator liên tục từ chối, đốt sạch lượt sửa cho một lỗi do chính spec
    gây ra.
    """
    out: dict[str, dict] = {}
    for v in (constraints or {}).get("variables") or []:
        name = str(v.get("name", "")).strip().lower()
        if not name:
            continue
        out[name] = {
            "min": parse_bound(v.get("min")),
            "max": parse_bound(v.get("max")),
            "role": str(v.get("role", "")).strip(),
        }

    # Bổ sung cận trên từ bước suy luận độ phức tạp khi trích xuất bỏ sót.
    for v in (complexity or {}).get("variables") or []:
        name = str(v.get("name", "")).strip().lower()
        if not name:
            continue
        slot = out.setdefault(name, {"min": None, "max": None, "role": v.get("role", "")})
        if slot["max"] is None:
            try:
                slot["max"] = int(float(v.get("numeric_max") or 0)) or None
            except (TypeError, ValueError):
                pass
    return out


def resolve_multi_testcase(constraints: dict | None) -> tuple[bool, str]:
    """
    Định dạng đầu vào có phải "đọc T rồi đọc T test case độc lập" hay không.

    Câu trả lời lấy từ `constraints.multi_test.present` do Giai đoạn 0 trích ra.
    Heuristic regex trước đây đã bị bỏ: nó khớp `\\btest cases?\\b` ở bất kỳ đâu
    trong đề, nên mọi bài chỉ cần nhắc tới cụm "test case" trong phần giải thích
    đều bị gán nhầm là multi-test.

    Dương tính giả KHÔNG vô hại như docstring cũ tuyên bố: `compile_dsl` dùng cờ
    này để bơm `min_subcases: 15` vào mọi family positive/negative, trong khi
    prompt tổng hợp lại ra lệnh "bài single-test thì in ĐÚNG MỘT testcase, cấm
    tạo vòng lặp". Bộ sinh kẹt giữa hai lệnh loại trừ nhau và đóng băng nguyên
    một instance cố định (đã quan sát trên 1017_E: 5/5 tệp giống hệt nhau).

    Khi không có dữ liệu, mặc định False vì hai hướng sai lệch không đối xứng:
    False sai chỉ làm mất một họ kiểm thử state-contamination, True sai làm hỏng
    bộ sinh của TOÀN BỘ family.
    """
    mt = (constraints or {}).get("multi_test") or {}
    present = mt.get("present")
    if isinstance(present, bool):
        return present, "constraint_extraction"
    return False, "unavailable_defaulted_false"


# --------------------------------------------------------------------------- #
# Giai đoạn 1 — Bộ phân tích chính (Main analyzer)
# --------------------------------------------------------------------------- #

def extract_constraints(problem_statement: str) -> dict:
    """
    Giai đoạn 0 — Trích xuất ràng buộc + test mẫu (PROMPT `constraint_extraction`).

    Một lần gọi phục vụ ba nơi:
      * suy luận độ phức tạp  — lấy cận số của từng biến thay vì regex mò N;
      * validator_builder     — lấy sample_inputs để giám sát bộ kiểm định;
      * PROMPT2/PROMPT3       — biết định dạng đầu vào và các "guaranteed that".

    Không bao giờ ném exception: hỏng thì trả về khung rỗng, các bước sau tự lùi
    về heuristic của riêng chúng.
    """
    empty = {
        "input_format": "", "output_format": "",
        "multi_test": {}, "variables": [], "guarantees": [], "answer_bounds": [],
        "sample_inputs": [], "sample_outputs": [],
    }
    try:
        result = chat_json(render_prompt("constraint_extraction",
                                         problem_statement=problem_statement))
    except Exception as e:
        empty["_error"] = f"{type(e).__name__}: {e}"[:200]
        return empty

    for key, default in empty.items():
        result.setdefault(key, default)
    return result


_NUM_TOKEN = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def parse_bound(text) -> float | None:
    """ "10^9", "1e18", "2*10^5", "2·10^{9}", "1 000 000" → số; không hiểu → None."""
    if text is None:
        return None
    t = str(text).strip().replace("{", "").replace("}", "").replace(" ", "").replace(",", "")
    t = t.replace("·", "*").replace("×", "*").replace(r"\cdot", "*").replace(r"\times", "*")
    if not t:
        return None
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\*?10\^([+-]?\d+)", t)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2))
    m = re.fullmatch(r"([+-]?)10\^([+-]?\d+)", t)
    if m:
        return (-1 if m.group(1) == "-" else 1) * 10.0 ** int(m.group(2))
    try:
        return float(t)
    except ValueError:
        return None


def answer_bound_violation(output: str, bounds: list[dict]) -> str | None:
    """
    Output của oracle vi phạm cam kết về ĐÁP ÁN của đề (answer_bounds trong
    constraints) → mô tả lỗi; không vi phạm / không có cam kết → None.

    1011_C: đề cam kết nhiên liệu ≤ 10^9 nhưng test sinh ra có đáp án ~10^38 → các
    lời giải đúng bất đồng (in số khổng lồ hoặc -1) và test vô giá trị. Validator chỉ
    kiểm INPUT nên không bắt được — phải kiểm output của oracle.
    """
    for b in bounds or []:
        lo, hi = parse_bound(b.get("min")), parse_bound(b.get("max"))
        if lo is None and hi is None:
            continue
        exempt = {str(x).strip() for x in b.get("exempt") or []}
        for tok in output.split():
            if tok in exempt or not _NUM_TOKEN.match(tok):
                continue
            v = float(tok)
            if (hi is not None and v > hi * (1 + 1e-9)) or (lo is not None and v < lo - 1e-9 * abs(lo)):
                return (f"the correct answer for this input is {tok[:40]}, but the statement "
                        f"guarantees it lies within [{b.get('min') or '-inf'}, {b.get('max') or 'inf'}]"
                        + (f" (\"{str(b.get('quote'))[:120]}\")" if b.get("quote") else "")
                        + " — such an input is not allowed")
    return None


def analyze_capability(
        problem_statement: str,
        oracle_code: str = "",
        oracle_lang: str = "",
        constraints: dict | None = None,
) -> dict:
    """
    PROMPT1: Phát biểu bài toán → bản đồ năng lực có cấu trúc (structured capability map).
    Bổ sung cho đầu ra của GPT bằng các thuật toán đã được chuẩn hóa và độ phức tạp được suy luận.

    `constraints` (tùy chọn): kết quả của prompt trích xuất ràng buộc
    (`prompts/constraint_extraction.txt`). Nếu có, nó được đưa vào bước suy luận
    độ phức tạp để LLM lấy cận biến từ dữ liệu đã parse thay vì đọc lại đề bài.
    """
    prompt = render_prompt("capability_analysis",
                           problem_statement=problem_statement,
                           oracle_code=oracle_code or "(not provided)",
                           oracle_lang=oracle_lang or "unknown",
                           constraints_json=json.dumps(constraints or {},
                                                       ensure_ascii=False, indent=2))
    cap = chat_json(prompt)

    # Chuẩn hóa tên các thuật toán
    raw_algos = cap.get("required_algorithms", [])
    cap["required_algorithms"] = normalize_algorithms(raw_algos)
    cap["_raw_algorithms"] = raw_algos  # Giữ nguyên bản gốc để phục vụ gỡ lỗi

    # Giai đoạn 1.4 — Suy luận độ phức tạp từ ORACLE (không còn fix cứng theo N_max).
    # LLM trả về công thức ký hiệu + cận biến; Python thay số và phân loại TLE.
    profile = infer_complexity_llm(problem_statement, oracle_code, oracle_lang, constraints)
    cap["complexity_expectations"] = profile
    cap["_inferred_n_max"] = profile["n_max"]
    cap["_var_max"] = profile.get("var_max", {})

    # Phát hiện định dạng nhiều test case → cho phép kiểm thử lỗi do trạng thái bị lưu lại giữa các test case.
    # Đây là một lớp lỗi tổng quát: các lời giải tái sử dụng trạng thái toàn cục/tĩnh (global/static state)
    # (ví dụ: bộ nhớ đệm (memo), bảng DP, các mảng visited hoặc accumulator) mà không đặt lại (reset)
    # chúng giữa các test case.
    cap["multi_test_case"], cap["_multi_test_source"] = resolve_multi_testcase(constraints)

    # Cận THẬT của từng biến (cả min lẫn max), lấy từ ràng buộc đã trích chứ
    # không đoán. compile_dsl dùng chúng để dựng size_range thay vì ghi cứng.
    cap["_var_bounds"] = variable_bounds(constraints, profile)
    if cap["multi_test_case"]:
        risk = (
            "state contamination: ANY global/static state reused across test cases without "
            "being reset — memoization/DP tables, count/frequency arrays, visited[]/seen[] "
            "flags, global containers (vector/list/deque/map/unordered_map/set/multiset/stack/"
            "queue/string, or Python list/dict/set/Counter) filled via push_back/append/insert "
            "and never cleared, prefix buffers, or running accumulators (sum/count/max). "
            "Leftover values from an earlier (often larger) case leak into a later case; the "
            "missing reset is the classic 'forgot to clear()/memset' bug"
        )
        cap.setdefault("implementation_risks", [])
        if risk not in cap["implementation_risks"]:
            cap["implementation_risks"].append(risk)
        dim = "inter_case_correlation (repeated parameter signatures across test cases in one file)"
        cap.setdefault("structural_dimensions", [])
        if dim not in cap["structural_dimensions"]:
            cap["structural_dimensions"].append(dim)

    # Đảm bảo tất cả các trường của lược đồ (schema) đều tồn tại (tránh phát sinh KeyError ở các bước xử lý tiếp theo)
    _LIST_FIELDS = (
        "critical_invariants", "complexity_risks", "structural_dimensions",
        "structural_taxonomy", "solution_space", "important_invariants",
        "implementation_risks",
    )
    for field in _LIST_FIELDS:
        cap.setdefault(field, [])

    cap.setdefault("constraint_pressure", {
        "time": "unknown", "memory": "unknown",
        "recursion": "unknown", "precision": "none",
    })

    cap.setdefault("answer_space", {
        "type": "unknown",
        "values": [],
        "forcing_constructions": {},
        "trivial_outputs": [],
        "distribution_target": "skewed_ok",
    })

    return cap

def save_capability(cap: dict, out_dir: Path) -> None:
    (out_dir / "capability.json").write_text(
        json.dumps(cap, ensure_ascii=False, indent=2), encoding="utf-8"
    )


