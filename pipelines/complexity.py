"""
Giai đoạn 1.4 — Suy luận độ phức tạp (Complexity inference).

Thay thế bảng ngưỡng N_max fix cứng bằng suy luận có kiểm chứng gồm 3 tầng:

  Tầng 1 (LLM)    : đọc oracle + đề bài + ràng buộc → CÔNG THỨC ký hiệu
                    ("n*log2(n)", "n*m", "2**n") + cận số của từng biến.
                    LLM chỉ làm việc nó giỏi: đọc code, đếm vòng lặp.
  Tầng 2 (Python) : thay số vào công thức, so với ngân sách TL × ops/s và
                    phân loại accepted / borderline / tle. Số học nằm ở đây,
                    KHÔNG nằm ở LLM — deterministic và audit được.
  Tầng 3 (đo đạc) : chạy oracle trên một dãy N tăng dần, fit độ dốc log–log
                    → số mũ thực nghiệm, đối chiếu với tuyên bố của LLM.
                    Tùy chọn, dùng để hạ confidence khi hai bên lệch nhau.

Khi tầng 1 thất bại (LLM lỗi / JSON hỏng / confidence quá thấp), hệ thống lùi về
bảng ngưỡng cũ `fallback_from_table()` để pipeline không bao giờ đứt.
"""

import math
import re
from .llm import chat_json, render_prompt

# --------------------------------------------------------------------------- #
# Tầng 2 — Đánh giá công thức ký hiệu một cách an toàn
# --------------------------------------------------------------------------- #

_OPS_CAP = 1e300          # trần để tránh tràn số khi gặp 2**n, fact(n)
_LOG_CAP = 300.0          # log10(ops) tối đa trước khi coi là vô hạn


def _fact(n: float) -> float:
    """Giai thừa chặn trên: n! vượt ngưỡng biểu diễn thì trả về vô cực."""
    n = int(n)
    if n < 0:
        return float("inf")
    if n > 170:                       # 171! > 1e308
        return float("inf")
    return float(math.factorial(n))


def _safe_pow(a: float, b: float) -> float:
    """Lũy thừa chặn trên: 2**200000 trả về vô cực thay vì treo máy."""
    if a <= 0:
        return 0.0 if a == 0 else float("inf")
    if b * math.log10(a) > _LOG_CAP:
        return float("inf")
    return float(a) ** float(b)


def _safe_log2(x: float) -> float:
    return math.log2(max(2.0, float(x)))


def _safe_log(x: float) -> float:
    return math.log(max(math.e, float(x)))


_ALLOWED_NAMES = {
    "log2": _safe_log2,
    "log": _safe_log,
    "sqrt": lambda x: math.sqrt(max(0.0, float(x))),
    "fact": _fact,
    "min": min,
    "max": max,
}

# Chỉ cho phép: tên biến, số, toán tử số học, dấu ngoặc, dấu phẩy.
_FORMULA_OK = re.compile(r"^[a-zA-Z_0-9\s\+\-\*/\(\),\.]+$")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
# Dấu chấm chỉ được phép nằm giữa các chữ số (số thực), không phải truy cập thuộc tính.
_ATTR_ACCESS = re.compile(r"\.\s*[A-Za-z_]")


def eval_formula(formula: str, env: dict[str, float]) -> float:
    """
    Thay số vào một công thức ký hiệu và trả về số phép toán ước lượng.

    Trả về float('inf') nếu công thức tràn số, float('nan') nếu không đánh giá
    được (cú pháp lạ, biến không khai báo). KHÔNG bao giờ ném exception ra ngoài
    — bên gọi phân loại theo giá trị trả về.
    """
    f = (formula or "").strip()
    if not f or not _FORMULA_OK.match(f) or _ATTR_ACCESS.search(f):
        return float("nan")

    namespace = dict(_ALLOWED_NAMES)
    namespace.update({k.lower(): float(v) for k, v in env.items()})

    # Mọi định danh xuất hiện trong công thức phải là hàm cho phép hoặc biến đã
    # khai báo — chặn triệt để `__class__`, `__import__`, ... chứ không chỉ lọc ký tự.
    if any(name not in namespace for name in _IDENT.findall(f)):
        return float("nan")

    # `**` bị viết lại thành _safe_pow để chặn 2**200000
    f = re.sub(r"([a-zA-Z_0-9\.\)]+)\s*\*\*\s*([a-zA-Z_0-9\.\(]+)", r"_p(\1,\2)", f)
    namespace["_p"] = _safe_pow

    try:
        val = eval(f, {"__builtins__": {}}, namespace)   # noqa: S307 — namespace bị khóa
    except Exception:
        return float("nan")

    try:
        val = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return min(val, _OPS_CAP) if val == val else float("nan")


def _fmt_ops(ops: float) -> str:
    if ops != ops:
        return "n/a"
    if math.isinf(ops):
        return ">1e300"
    if ops < 1e4:
        return f"{ops:.0f}"
    return f"{ops:.2e}"


# --------------------------------------------------------------------------- #
# Tầng 2 — Phân loại theo ngân sách phép toán
# --------------------------------------------------------------------------- #

# Hệ số nới: dưới 1× ngân sách coi là qua, trên BORDERLINE_FACTOR× coi là chắc TLE,
# ở giữa là vùng xám (phụ thuộc hằng số, cache, ngôn ngữ thí sinh).
BORDERLINE_FACTOR = 10.0


def classify(ops: float, budget: float) -> str:
    if ops != ops:
        return "unknown"
    if ops <= budget:
        return "accepted"
    if ops <= budget * BORDERLINE_FACTOR:
        return "borderline"
    return "tle"


def _var_env(variables: list[dict]) -> dict[str, float]:
    """variables[] của LLM → {tên biến thường: cận số}."""
    env: dict[str, float] = {}
    for v in variables or []:
        name = str(v.get("name", "")).strip().lower()
        if not name:
            continue
        try:
            env[name] = float(v.get("numeric_max", 0) or 0)
        except (TypeError, ValueError):
            continue
    return env


def _dominant_n(variables: list[dict], env: dict[str, float]) -> int:
    """
    Chọn N_max đại diện cho DSL compiler: biến có vai trò size/length lớn nhất,
    ưu tiên cận aggregate (sum of N) vì đó mới là worst case thật sự.
    """
    best = 0
    agg = 0
    for v in variables or []:
        name = str(v.get("name", "")).lower()
        role = str(v.get("role", "")).lower()
        val = env.get(name, 0)
        if role in ("size", "length", "count", "query") and val > 0:
            if v.get("aggregate"):
                agg = max(agg, int(val))
            else:
                best = max(best, int(val))
    return agg or best or int(max(env.values(), default=1000))


# --------------------------------------------------------------------------- #
# Tầng 1 + 2 — Điểm vào chính
# --------------------------------------------------------------------------- #

MIN_CONFIDENCE = 0.35


def infer_complexity_llm(
        problem_statement: str,
        oracle_code: str,
        oracle_lang: str = "unknown",
        constraints: dict | None = None,
) -> dict:
    """
    Suy luận kỳ vọng độ phức tạp từ ORACLE + đề bài + ràng buộc đã trích xuất.

    Trả về profile đã được Python định lượng:
      {
        "expected", "would_tle",            # tương thích ngược với schema cũ
        "n_max", "variables", "budget_ops",
        "oracle_complexity", "accepted", "tle", "borderline",
        "stress_target", "confidence", "source"
      }
    Không bao giờ ném exception: mọi lỗi đều rơi về `fallback_from_table`.
    """
    import json

    try:
        prompt = render_prompt(
            "complexity_inference",
            problem_statement=problem_statement,
            oracle_code=oracle_code or "(not provided)",
            oracle_lang=oracle_lang or "unknown",
            constraints_json=json.dumps(constraints or {}, ensure_ascii=False, indent=2),
        )
        raw = chat_json(prompt, temperature=0.2)
    except Exception as e:
        return fallback_from_table(problem_statement, reason=f"llm_error: {e}")

    variables = raw.get("variables") or []
    env = _var_env(variables)
    if not env:
        return fallback_from_table(problem_statement, reason="no_variables_returned")

    budget_cfg = raw.get("budget") or {}
    try:
        tl = float(budget_cfg.get("time_limit_s") or 2.0)
        ops_s = float(budget_cfg.get("ops_per_second") or 1e8)
    except (TypeError, ValueError):
        tl, ops_s = 2.0, 1e8
    budget = max(1.0, tl * ops_s)

    def _score(items: list[dict]) -> list[dict]:
        out = []
        for it in items or []:
            formula = str(it.get("formula", ""))
            ops = eval_formula(formula, env)
            out.append({
                "label": it.get("label", formula),
                "formula": formula,
                "est_ops": None if ops != ops else (float("inf") if math.isinf(ops) else ops),
                "est_ops_str": _fmt_ops(ops),
                "verdict": classify(ops, budget),
                "reason": it.get("reason", ""),
            })
        return out

    accepted = _score(raw.get("accepted_classes"))
    candidates = _score(raw.get("tle_candidates"))

    oc = raw.get("oracle_complexity") or {}
    oracle_ops = eval_formula(str(oc.get("time_formula", "")), env)
    oc["est_ops_str"] = _fmt_ops(oracle_ops)
    oc["verdict_at_max"] = classify(oracle_ops, budget)

    # Cảnh báo nhất quán: oracle đã AC nên PHẢI nằm trong ngân sách.
    # Nếu không, hoặc công thức sai, hoặc cận biến sai → hạ confidence.
    warnings: list[str] = []
    if oc["verdict_at_max"] == "tle":
        warnings.append(
            f"oracle's own complexity {oc.get('time_label')} = {oc['est_ops_str']} ops "
            f"exceeds budget {_fmt_ops(budget)} — formula or bounds likely wrong"
        )

    confidence = float(raw.get("confidence") or 0.0)
    if warnings:
        confidence = min(confidence, 0.4)
    if confidence < MIN_CONFIDENCE:
        fb = fallback_from_table(problem_statement, reason=f"low_confidence={confidence:.2f}")
        fb["_llm_attempt"] = raw
        return fb

    would_tle = [c["label"] for c in candidates if c["verdict"] == "tle"]
    n_max = _dominant_n(variables, env)

    return {
        # --- các khóa tương thích ngược với _COMPLEXITY_TABLE cũ ---
        "expected": oc.get("time_label", "unknown"),
        "would_tle": would_tle,
        # --- phần mở rộng ---
        "n_max": n_max,
        # `variables` mang CẢ HAI cận của mọi biến đầu vào — đây là nguồn chuẩn
        # để bộ sinh rút giá trị, không chỉ để tính độ phức tạp.
        "variables": variables,
        "var_max": {k: v for k, v in env.items()},
        "budget_ops": budget,
        "time_limit_s": tl,
        "ops_per_second": ops_s,
        "oracle_complexity": oc,
        "accepted": accepted,
        "tle": [c for c in candidates if c["verdict"] == "tle"],
        "borderline": [c for c in candidates if c["verdict"] == "borderline"]
                      + [c for c in accepted if c["verdict"] == "borderline"],
        "stress_target": raw.get("stress_target") or {},
        "confidence": confidence,
        "warnings": warnings,
        "notes": raw.get("notes", ""),
        "source": "llm+symbolic",
    }


# --------------------------------------------------------------------------- #
# Fallback — bảng ngưỡng cũ, giữ lại làm lưới an toàn
# --------------------------------------------------------------------------- #

_COMPLEXITY_TABLE = [
    (10,         "O(N!) or O(2^N)",     ["O(N²)", "O(N³)", "O(N log N)", "O(N)"]),
    (20,         "O(2^N)",              ["O(N³)", "O(N log N)", "O(N)"]),
    (500,        "O(N³)",               ["O(N log N)", "O(N)"]),
    (5_000,      "O(N²)",               ["O(N log N)", "O(N)"]),
    (100_000,    "O(N log N)",          ["O(N²)", "O(N³)"]),
    (1_000_000,  "O(N) or O(N log N)",  ["O(N²)", "O(N³)"]),
    (10_000_000, "O(N)",                ["O(N log N)", "O(N²)"]),
]

_NMAX_PATTERNS = [
    r'n\s*[≤<=]\s*([\d_]+)',
    r'([\d_]+)\s*[≥>=]\s*n\b',
    r'\b(\d[\d_]*)\s*(?:points|nodes|vertices|elements|numbers)',
]


def extract_n_max(problem_text: str) -> int | None:
    """Heuristic regex cũ. Chỉ còn dùng trong đường fallback."""
    candidates = []
    for pat in _NMAX_PATTERNS:
        for m in re.finditer(pat, problem_text, re.IGNORECASE):
            try:
                candidates.append(int(m.group(1).replace("_", "")))
            except ValueError:
                pass
    return max(candidates) if candidates else None


def fallback_from_table(problem_statement: str, reason: str = "") -> dict:
    """Lùi về bảng ngưỡng N_max → độ phức tạp khi tầng LLM không dùng được."""
    n_max = extract_n_max(problem_statement) or 1000
    expected, tle = "O(N)", ["O(N log N)", "O(N²)"]
    for threshold, exp, tle_list in _COMPLEXITY_TABLE:
        if n_max <= threshold:
            expected, tle = exp, tle_list
            break
    return {
        "expected": expected,
        "would_tle": tle,
        "n_max": n_max,
        "variables": [],
        "var_max": {"n": float(n_max)},
        "budget_ops": 2e8,
        "time_limit_s": 2.0,
        "ops_per_second": 1e8,
        "oracle_complexity": {},
        "accepted": [],
        "tle": [{"label": t, "formula": "", "est_ops_str": "?", "verdict": "tle"} for t in tle],
        "borderline": [],
        "stress_target": {"n": n_max},
        "confidence": 0.3,
        "warnings": [f"fell back to static table ({reason})"],
        "notes": reason,
        "source": "static_table",
    }


# --------------------------------------------------------------------------- #
# Tầng 3 — Kiểm chứng thực nghiệm bằng chính oracle
# --------------------------------------------------------------------------- #

def fit_exponent(samples: list[tuple[float, float]]) -> float | None:
    """
    Fit độ dốc hồi quy tuyến tính của log(t) theo log(n) → số mũ thực nghiệm.

    Độ dốc ≈ 1.0 → O(N); ≈ 1.1–1.2 → O(N log N); ≈ 2.0 → O(N²).
    Cần ít nhất 3 điểm có thời gian đo được khác 0.
    """
    pts = [(math.log(n), math.log(t)) for n, t in samples if n > 1 and t > 1e-4]
    if len(pts) < 3:
        return None
    k = len(pts)
    sx = sum(x for x, _ in pts)
    sy = sum(y for _, y in pts)
    sxx = sum(x * x for x, _ in pts)
    sxy = sum(x * y for x, y in pts)
    denom = k * sxx - sx * sx
    if abs(denom) < 1e-12:
        return None
    return (k * sxy - sx * sy) / denom


def cross_check(profile: dict, samples: list[tuple[float, float]]) -> dict:
    """
    Đối chiếu số mũ đo được với công thức LLM tuyên bố.

    Ghi kết quả vào profile["empirical"] và hạ confidence nếu lệch > 0.5 bậc.
    `samples` là [(n, oracle_seconds), ...] thu được khi chạy oracle trên
    size sweep — pipeline đã ghi sẵn thời gian chạy oracle cho mỗi family.
    """
    slope = fit_exponent(samples)
    if slope is None:
        profile["empirical"] = {"status": "insufficient_samples", "points": len(samples)}
        return profile

    env = dict(profile.get("var_max") or {})
    formula = (profile.get("oracle_complexity") or {}).get("time_formula", "")
    predicted = None
    if formula and env:
        # Số mũ dự đoán = độ dốc của log(ops) theo log(n) quanh n_max
        n = float(profile.get("n_max") or 0) or max(env.values(), default=0)
        if n > 4:
            lo = eval_formula(formula, {**env, "n": n / 4})
            hi = eval_formula(formula, {**env, "n": n})
            if lo == lo and hi == hi and lo > 0 and math.isfinite(hi):
                predicted = math.log(hi / lo) / math.log(4.0)

    emp = {"status": "ok", "measured_exponent": round(slope, 3),
           "predicted_exponent": None if predicted is None else round(predicted, 3),
           "points": len(samples)}

    if predicted is not None and abs(slope - predicted) > 0.5:
        emp["status"] = "mismatch"
        emp["message"] = (
            f"oracle measured ~N^{slope:.2f} but LLM claimed "
            f"{(profile.get('oracle_complexity') or {}).get('time_label')} (~N^{predicted:.2f})"
        )
        profile["confidence"] = min(profile.get("confidence", 1.0), 0.5)
        profile.setdefault("warnings", []).append(emp["message"])

    profile["empirical"] = emp
    return profile
