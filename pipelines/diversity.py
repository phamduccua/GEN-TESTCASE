"""
Các chỉ số đa dạng của test.

Trọng tâm hiện tại: phát hiện bộ sinh KHÔNG ngẫu nhiên. Mỗi họ kiểm thử (một
nhánh `-type` của generator chủ đề) chạy K lệnh cmd khác nhau; nếu nhánh đó bỏ
qua tham số và không rút số bằng rnd thì cả K tệp giống hệt nhau. Khi đó ta trả tiền
judge cho K lần chấm nhưng chỉ thực sự có MỘT test, và bộ test tỏ ra đa dạng hơn
thực tế rất nhiều.
"""

# Chỉ dùng khi KHÔNG có spec để tra: đầu vào ngắn hơn ngưỡng này thì trùng nhau
# có thể chấp nhận được. Đây là phương án dự phòng yếu — hãy luôn truyền spec.
MIN_LEN_FOR_DIVERSITY = 40


def variation_allowed(spec: dict | None) -> tuple[bool, str]:
    """
    Đặc tả họ kiểm thử có cho phép các lần chạy khác nhau không?

    Đây mới là tín hiệu đúng để phán xét việc K tệp trùng nhau — KHÔNG phải độ
    dài đầu vào. Một đầu vào 5 byte như "1\\n10\\n" trông giống ca biên, nhưng nếu
    spec cho phép n chạy tới 10^9 và T tới 10^4 thì việc in cứng n=10 năm lần là
    generator lười, không phải ràng buộc của bài toán.
    """
    if not spec:
        return False, "không có spec để tra"

    c = spec.get("constraints") or {}

    if (c.get("min_subcases") or 0) >= 2:
        return True, f"spec yêu cầu >= {c['min_subcases']} sub-testcase"
    if (sr := c.get("size_range")) and sr.get("max", 0) > sr.get("min", 0):
        return True, f"spec cho phép kích thước trong [{sr['min']}, {sr['max']}]"

    var_max = c.get("var_max") or {}
    wide = {k: v for k, v in var_max.items() if isinstance(v, (int, float)) and v > 1}
    if wide:
        return True, f"spec cho phép biến thiên: {wide}"

    return False, "spec ghim đúng một cấu hình"


def input_diversity(inputs: list[str], spec: dict | None = None) -> dict:
    """
    Đo mức đa dạng giữa K tệp đầu vào của cùng một họ kiểm thử.

    Trả về:
      distinct        số tệp phân biệt
      total           K
      ratio           distinct / K
      degenerate      True nếu tất cả giống hệt nhau TRONG KHI spec cho phép khác
      reason          giải thích ngắn gọn
    """
    total = len(inputs)
    if total <= 1:
        return {"distinct": total, "total": total, "ratio": 1.0,
                "degenerate": False, "reason": "chỉ có một tệp"}

    distinct = len(set(inputs))
    # DẠNG CHUẨN: sắp xếp các dòng rồi mới so. Nếu K tệp chỉ là hoán vị của cùng
    # một tập dữ liệu thì generator thực chất tạo ra ĐÚNG MỘT bộ dữ liệu, dù
    # `distinct` báo 5/5. Quan sát thật: bộ sinh chỉ gọi random.shuffle() trên
    # danh sách điểm còn mọi toạ độ đều tính tất định — 4/5 tệp khác byte nhưng
    # 1/5 dạng chuẩn, và oracle trả cùng một đáp án cho cả năm.
    canonical = len({"\n".join(sorted(s.split("\n"))) for s in inputs})
    max_len = max(len(s) for s in inputs)
    could_vary, why = variation_allowed(spec)
    if spec is None:                       # dự phòng khi không có spec
        could_vary, why = max_len >= MIN_LEN_FOR_DIVERSITY, f"đầu vào {max_len} byte"

    degenerate = distinct == 1 and could_vary
    # Ngẫu nhiên hoá HÌNH THỨC: các tệp khác nhau nhưng chỉ khác thứ tự.
    cosmetic = distinct > 1 and canonical == 1 and could_vary

    if degenerate:
        reason = (f"cả {total} tệp giống hệt nhau trong khi {why} — "
                  f"nhánh generator hardcode, bỏ qua tham số lệnh")
    elif cosmetic:
        reason = (f"{distinct}/{total} tệp khác byte nhưng chỉ là HOÁN VỊ của cùng "
                  f"một tập dữ liệu — chỉ xáo thứ tự, mọi giá trị đều tất định")
    elif distinct == 1:
        reason = f"trùng nhau nhưng {why} — chấp nhận được"
    elif distinct < total:
        reason = f"{distinct}/{total} tệp phân biệt"
    else:
        reason = f"tất cả phân biệt ({canonical}/{total} dạng chuẩn khác nhau)"

    return {"distinct": distinct, "total": total,
            "canonical_distinct": canonical,
            "ratio": round(distinct / total, 3),
            "degenerate": degenerate, "cosmetic": cosmetic, "reason": reason,
            "variation_allowed": could_vary}


def intra_case_diversity(inputs: list[str], outputs: list[str],
                         multi_test: bool) -> dict:
    """
    Đo đa dạng BÊN TRONG từng tệp, khác hẳn với đa dạng giữa các tệp.

    Một bộ sinh có thể qua được `input_diversity` bằng cách tạo 5 tệp khác nhau
    mà mỗi tệp lại là T bản sao của cùng một sub-testcase. Ở đây ta bắt chuyện đó.

    Hai chỉ số, đo hai thứ khác nhau:

      input_line_ratio   dòng dữ liệu phân biệt / tổng dòng dữ liệu.
                         Thấp = generator lặp lại cùng một sub-case. Đây là lười
                         thật, không phụ thuộc ý đồ của họ kiểm thử.

      answer_line_ratio  dòng đáp án phân biệt / tổng dòng đáp án.
                         Thấp nghĩa là một lời giải chỉ in hằng số cũng qua được
                         tệp này. NHƯNG thấp không phải lúc nào cũng sai: theo
                         thiết kế OUTPUT COVERAGE, nhiều họ kiểm thử CỐ TÌNH ép
                         mọi sub-case về cùng một `target_answer`. Vì vậy chỉ số
                         này chỉ để BÁO CÁO, không dùng để bắt sửa lại.
    """
    def _ratio(text: str, skip_first: bool) -> tuple[int, int]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if skip_first and lines:
            lines = lines[1:]              # bỏ dòng T
        return (len(set(lines)), len(lines))

    in_pairs = [_ratio(s, multi_test) for s in inputs]
    out_pairs = [_ratio(s, False) for s in outputs]

    def _mean(pairs: list[tuple[int, int]]) -> float:
        usable = [(d, t) for d, t in pairs if t > 0]
        return round(sum(d / t for d, t in usable) / len(usable), 3) if usable else 1.0

    in_ratio, out_ratio = _mean(in_pairs), _mean(out_pairs)

    # Lười một cách rõ ràng: trong tệp có từ 3 dòng dữ liệu trở lên mà chỉ có
    # ĐÚNG MỘT dòng phân biệt — tức là cùng một sub-case lặp đi lặp lại.
    degenerate = any(d == 1 and t >= 3 for d, t in in_pairs)

    # Rủi ro "lời giải in hằng số cũng qua" xảy ra KHI VÀ CHỈ KHI cả tệp chỉ có
    # đúng một đáp án phân biệt. Không được dùng ngưỡng tỷ lệ ở đây: với T=50000
    # trên bài mà đáp án chỉ nằm trong 0..81, tỷ lệ phân biệt tối đa đã là 0.0016
    # — mọi ngưỡng tỷ lệ đều báo động giả cho mọi test hiệu năng.
    answer_distincts = [d for d, t in out_pairs if t >= 3]
    single_answer = bool(answer_distincts) and min(answer_distincts) == 1

    return {
        "input_line_ratio": in_ratio,
        "answer_line_ratio": out_ratio,
        "min_distinct_answers": min(answer_distincts) if answer_distincts else None,
        "single_answer_file": single_answer,
        "degenerate": degenerate,
        "reason": ("mọi dòng dữ liệu trong tệp giống hệt nhau — cùng một "
                   "sub-testcase bị lặp lại")
                  if degenerate else
                  f"dữ liệu {in_ratio * 100:.0f}% dòng phân biệt, "
                  f"đáp án {out_ratio * 100:.0f}% dòng phân biệt",
    }


def subcase_shortfall(inputs: list[str], spec: dict | None,
                      multi_test: bool) -> dict | None:
    """
    Generator có tôn trọng `min_subcases` không?

    Với định dạng nhiều test case, dòng đầu là T. Spec đòi >= 15 sub-testcase mà
    generator in T=1 là bỏ qua đặc tả một cách trắng trợn — và đây là kiểm tra
    tất định, không cần đoán như phép đo đa dạng.

    Chỉ áp dụng khi bài THẬT SỰ là định dạng nhiều test case; nếu không thì dòng
    đầu chẳng phải T và mọi kết luận đều vô nghĩa.
    """
    if not multi_test or not inputs:
        return None
    required = ((spec or {}).get("constraints") or {}).get("min_subcases") or 0
    if required < 2:
        return None

    counts = []
    for s in inputs:
        head = s.strip().split()
        if not head:
            return None
        try:
            counts.append(int(head[0]))
        except ValueError:
            return None                    # dòng đầu không phải số → không kết luận
    worst = min(counts)
    if worst >= required:
        return None
    return {"worst": worst, "required": required, "counts": counts}


def diversity_profile(results: list[dict]) -> dict:
    """Gộp chỉ số đa dạng của mọi họ kiểm thử để làm quality gate ở cuối."""
    fams = [r for r in results if "input_diversity" in r]
    degenerate = [r["name"] for r in fams if r["input_diversity"].get("degenerate")]
    partial = [r["name"] for r in fams
               if not r["input_diversity"].get("degenerate")
               and r["input_diversity"].get("ratio", 1.0) < 1.0]
    intra = [r for r in results if r.get("intra_case_diversity")]

    def _mean(key: str) -> float:
        vals = [r["intra_case_diversity"].get(key, 1.0) for r in intra]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    return {
        "families_measured": len(fams),
        "degenerate_families": degenerate,
        "partial_duplicate_families": partial,
        "mean_distinct_ratio": round(
            sum(r["input_diversity"]["ratio"] for r in fams) / len(fams), 3
        ) if fams else 0.0,
        # Đa dạng bên trong từng tệp — trục hoàn toàn khác với ba khoá ở trên,
        # vốn chỉ so sánh các tệp với nhau.
        "mean_intra_input_ratio": _mean("input_line_ratio"),
        "mean_intra_answer_ratio": _mean("answer_line_ratio"),
        "single_answer_families": [
            r["name"] for r in intra
            if r["intra_case_diversity"].get("single_answer_file")
        ],
    }


def fingerprint(test_input: str) -> dict:
    """Đặc trưng cấu trúc không phụ thuộc giá trị cụ thể:
       n_subcases (T), n_distinct, n_min/max/mean, edge_density_buckets,
       weight_sign_ratio (âm/dương), duplicate_ratio."""
    # Placeholder for future implementation
    return {}

def size_profile(results: list[dict]) -> dict:
    """Phân bố input_bytes & số sub-testcase across families → phát hiện 'test tí hon'."""
    profile = {
        "tiny_families": 0,
        "large_families": 0,
        "total_families": len(results)
    }
    for r in results:
        size = r.get("input_bytes", 0)
        # Trường hợp `scale == "min"` NÊN nhỏ — đó là bản chất của nó. Miễn trừ
        # theo `scale` thay cho nhãn category cũ đã bị bỏ khỏi luồng.
        if size < 500 and r.get("scale") not in ("min", "small"):
            profile["tiny_families"] += 1
        elif size > 10000:
            profile["large_families"] += 1
    return profile