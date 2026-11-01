"""
Giai đoạn 5.5 — Phân tích phân phối đầu ra.

Phân tích phân phối đầu ra của oracle trên tập các trường hợp kiểm thử (test case) được sinh ra nhằm phát hiện:
  - sự mất cân bằng của đầu ra (nguy cơ false-positive / bộ giải tầm thường)
  - sự không khớp của target_answer (bộ sinh tạo ra đáp án sai)
  - sự chi phối của đầu ra chiếm ưu thế (một đáp án được mã hóa cứng duy nhất cũng có thể vượt qua)
"""

from __future__ import annotations
from collections import Counter

def normalize_output(s: str) -> str:
    """Loại bỏ khoảng trắng ở đầu và cuối, đồng thời chuẩn hóa khoảng trắng để phục vụ việc so sánh."""
    return "\n".join(line.strip() for line in s.strip().splitlines())

def output_distribution(results: list[dict]) -> dict:
    """
    Đếm số lượng đầu ra khác biệt của oracle trên toàn bộ kết quả các trường hợp kiểm thử.

    Mỗi phần tử trong results phải chứa khóa 'oracle_output'.
    Giá trị trả về:
      distinct_outputs   int    số lượng giá trị đầu ra duy nhất
      dominant_ratio     float  tỷ lệ được bao phủ bởi giá trị đầu ra phổ biến nhất
      histogram          dict   {output: count} của 10 giá trị xuất hiện nhiều nhất
      total              int    tổng số trường hợp kiểm thử đã được phân tích
    """
    counter: Counter = Counter()
    for r in results:
        raw = r.get("oracle_output", "")
        counter[normalize_output(raw)] += 1

    total = sum(counter.values()) or 1
    top_val, top_n = counter.most_common(1)[0] if counter else ("", 0)

    return {
        "distinct_outputs": len(counter),
        "dominant_output": top_val[:80],          # truncate long outputs for display
        "dominant_ratio": round(top_n / total, 4),
        "histogram": {k[:80]: v for k, v in counter.most_common(10)},
        "total": sum(counter.values()),
    }

def detect_trivial_vulnerability(dist: dict, threshold: float = 0.85) -> str | None:
    """
    Trả về một chuỗi cảnh báo nếu phân phối đầu ra mất cân bằng đến mức
    một bộ giải mã hóa cứng giá trị đầu ra chiếm ưu thế có thể vượt qua
    một tỷ lệ `threshold` các trường hợp kiểm thử.
    Trả về None nếu phân phối có vẻ cân bằng.
    """
    ratio = dist.get("dominant_ratio", 0.0)
    distinct = dist.get("distinct_outputs", 1)
    if ratio >= threshold:
        dominant = dist.get("dominant_output", "?")
        pct = ratio * 100
        return (
            f"FALSE-POSITIVE RISK: {pct:.0f}% of tests have output='{dominant}'. "
            f"A solver that always prints '{dominant}' would pass {pct:.0f}% of tests."
        )
    if distinct == 1:
        dominant = dist.get("dominant_output", "?")
        return (
            f"FALSE-POSITIVE RISK: ALL {dist.get('total',0)} tests produce the SAME output "
            f"('{dominant}'). Any solver hardcoding this answer passes all tests."
        )
    return None

def check_target_matches(results: list[dict]) -> list[str]:
    """
    Đối với mỗi kết quả có chứa 'target_answer', kiểm tra xem đầu ra của oracle
    có thực sự khớp với giá trị đó hay không.
    Trả về danh sách các chuỗi cảnh báo về sự không khớp.
    """
    mismatches = []
    for r in results:
        target = str(r.get("target_answer", "")).strip()
        if not target or target == "mixed":
            continue
        raw = r.get("oracle_output", "")
        if raw.startswith("<") and " bytes sha256:" in raw:
            continue                      # output dài đã thay bằng băm — không so được
        actual = normalize_output(raw)
        # For multi-test input the oracle output is T lines; check if all lines match target
        lines = [ln.strip() for ln in actual.splitlines() if ln.strip()]
        if not lines:
            continue
        # All lines should equal target for single-answer-per-test problems
        if not all(ln == target for ln in lines):
            name = r.get("name", r.get("dir", "?"))
            mismatches.append(
                f"[TARGET MISMATCH] family='{name}' target_answer='{target}' "
                f"but oracle returned: {lines[:5]}"
            )
    return mismatches

def summarize_trivial_killing(results: list[dict], trivial_labels: list[str]) -> dict:
    """
    Kiểm tra những bộ giải tầm thường nào vẫn vượt qua được bộ kiểm thử.
    Một bộ giải tầm thường được coi là "bị loại" nếu có ít nhất MỘT
    trường hợp kiểm thử chứa nó trong danh sách 'killed'.

    Giá trị trả về:
      trivial_survivors    list[str]  nhãn của các bộ giải tầm thường không bị loại bởi bất kỳ trường hợp kiểm thử nào
      all_trivial_killed   bool       True chỉ khi mọi bộ giải tầm thường đều bị loại
      kill_summary         dict       {label: số lượng trường hợp kiểm thử đã loại bộ giải đó}
    """
    kill_count: dict[str, int] = {label: 0 for label in trivial_labels}

    for r in results:
        killed_set = set(r.get("metrics", {}).get("killed", []))
        for label in trivial_labels:
            if label in killed_set:
                kill_count[label] += 1

    survivors = [lbl for lbl, n in kill_count.items() if n == 0]
    return {
        "trivial_survivors": survivors,
        "all_trivial_killed": len(survivors) == 0,
        "kill_summary": kill_count,
    }

