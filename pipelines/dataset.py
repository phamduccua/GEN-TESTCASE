"""
Tầng dữ liệu cho benchmark.

Ghép hai nguồn:
  1. `đata.xlsx`  — cột `id` + `ground-truth` (lời giải oracle do người dùng chọn)
  2. Code-Contests-Plus (HuggingFace arrow, load_from_disk) — description,
     time_limit, memory_limit, checker, correct_submissions[], incorrect_submissions[]

Kết quả: danh sách `Problem`, mỗi bài mang đủ đề bài + oracle + hai tập bài nộp
đã gán nhãn sẵn (đây chính là ground-truth để tính TP/TN/FP/FN).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Judge0 language_id. Dataset dùng nhãn 'cpp' | 'java' | 'py3' | 'py2'.
LANG_ID = {
    "cpp": 54, "c++": 54, "cxx": 54,
    "c": 50,
    "java": 62,
    "py3": 71, "python3": 71, "python": 71,
    "py2": 70, "python2": 70,
}


# Judge0 luôn ghi mã nguồn Java vào Main.java rồi chạy lớp `Main`. Bài nộp nào
# khai báo `public class Solution` sẽ chết ở bước biên dịch với
# "class Solution is public, should be declared in a file named Solution.java".
# Trong tập benchmark này Java chiếm ~25% số bài nộp, nên nếu không đổi tên lớp
# thì một phần tư dữ liệu biến thành Compilation Error và ma trận nhầm lẫn hỏng.
_JAVA_PUBLIC_CLASS = re.compile(
    r"\bpublic\s+(?:final\s+|abstract\s+|strictfp\s+)*class\s+([A-Za-z_$][\w$]*)")
_JAVA_MAIN_CLASS = re.compile(
    r"\bclass\s+([A-Za-z_$][\w$]*)[^{]*\{(?:[^{}]|\{[^{}]*\})*?\bstatic\s+void\s+main\s*\(")


# Phương thức điểm-vào `main(String[] args)` — phải giữ nguyên tên kể cả khi lớp
# cũng tên `main`, nếu không JVM báo "Main method not found in class Main".
_JAVA_MAIN_METHOD = re.compile(r"\s*\(\s*(?:final\s+)?String\b")


def normalize_java(code: str) -> str:
    """Đổi tên lớp điểm-vào của bài nộp Java thành `Main` cho khớp Judge0."""
    m = _JAVA_PUBLIC_CLASS.search(code) or _JAVA_MAIN_CLASS.search(code)
    if not m:
        return code
    name = m.group(1)
    if name == "Main":
        return code

    # Đổi tên theo nguyên từ: bắt cả `new Foo()` và `Foo.method()`, không đụng
    # tới các định danh chỉ chứa tên đó như một phần (FooBar, myFoo).
    def _sub(hit: re.Match) -> str:
        if _JAVA_MAIN_METHOD.match(code, hit.end()):
            return hit.group(0)      # đây là `main(String...)`, không phải tên lớp
        return "Main"

    return re.sub(rf"\b{re.escape(name)}\b", _sub, code)


@dataclass
class Submission:
    code: str
    language: str
    label: str
    is_correct: bool          # nhãn ground-truth từ dataset

    @property
    def language_id(self) -> int | None:
        return LANG_ID.get(self.language.lower())

    @property
    def judge_code(self) -> str:
        """Mã nguồn đã chỉnh cho phù hợp máy chấm (hiện chỉ Java cần)."""
        if self.language.lower() == "java":
            return normalize_java(self.code)
        return self.code


@dataclass
class Problem:
    id: str
    title: str
    description: str
    oracle_code: str
    oracle_lang: str = "cpp"
    time_limit_ms: int = 1000
    memory_limit_mb: int = 256
    checker_kind: str = "token"     # token | float | special
    checker_eps: float = 0.0
    correct: list[Submission] = field(default_factory=list)
    incorrect: list[Submission] = field(default_factory=list)

    @property
    def oracle_language_id(self) -> int:
        return LANG_ID.get(self.oracle_lang.lower(), 54)


# --------------------------------------------------------------------------- #
# Phân loại checker — quyết định cách so sánh đầu ra
# --------------------------------------------------------------------------- #

# Special judge BẮT BUỘC phải đọc lại file input để tự kiểm tra đáp án của thí
# sinh; một comparator thuần chỉ chạm vào `ouf` (output thí sinh) và `ans` (đáp
# án chuẩn). Việc dùng `inf.` là dấu hiệu tin cậy hơn hẳn `setName(...)` — trong
# tập benchmark này 32 checker không hề có setName và 18 cái dùng setName("%s").
_READS_INPUT = re.compile(r"\binf\s*\.")
_READS_DOUBLE = re.compile(
    r"readDouble|readReal|readStrictDouble|doubleCompare|doubleDelta")
_EPS = re.compile(r"(?:error|EPS|eps)\s*=\s*([0-9.eE+-]+)")


def classify_checker_regex(checker_src: str) -> tuple[str, float]:
    """Dự phòng bằng regex khi tầng LLM không dùng được."""
    src = (checker_src or "").strip()
    if not src:
        return "token", 0.0

    if _READS_INPUT.search(src):
        return "special", 0.0

    if _READS_DOUBLE.search(src):
        m = _EPS.search(src)
        try:
            return "float", float(m.group(1)) if m else 1e-6
        except (TypeError, ValueError):
            return "float", 1e-6

    return "token", 0.0


@lru_cache(maxsize=512)
def classify_checker(checker_src: str) -> tuple[str, float]:
    """
    checker C++ (testlib) → ("token" | "float" | "special", eps).

    "special" nghĩa là bài có thể có NHIỀU đáp án hợp lệ; so khớp đầu ra với
    oracle ở đó sẽ đếm nhầm lời giải đúng thành FP.

    LAI GHÉP, và thứ tự ở đây là có chủ đích.

    Việc checker có truy cập luồng `inf` hay không là một CHỨNG MINH, không phải
    heuristic: không đọc được input thì nó không có cách nào tự thẩm định đáp án,
    chỉ còn nước so `ouf` với `ans`, tức là không thể là special judge. Ở nhánh
    đó ta quyết định bằng mã nguồn và KHÔNG hỏi LLM.

    (Đo thực tế: khi để LLM tự quyết toàn bộ, nó gán nhầm 1017_E — một checker
    `nyesno` chuẩn — thành "special", vì bị chữ "multiple YES/NO" trong setName
    đánh lừa. Chữ "multiple" ở đó chỉ số lượng token, không phải số đáp án hợp lệ.)

    LLM chỉ được gọi ở nhánh THỰC SỰ mơ hồ: checker có chạm `inf`, và khi đó cần
    phân biệt "đọc input để tự thẩm định" (special thật) với "đọc lướt qua rồi
    vẫn so ouf với ans" (vẫn là token). Có nhớ đệm; hỏng thì lùi về regex.
    """
    src = (checker_src or "").strip()
    if not src:
        return "token", 0.0

    if not _READS_INPUT.search(src):
        # Không truy cập được input ⇒ không thể là special judge. Chỉ còn phân
        # biệt so token hay so số thực, việc này regex làm tất định và đủ chính xác.
        return classify_checker_regex(src)

    try:
        from .llm import chat_json, render_prompt
        result = chat_json(render_prompt("checker_classification", checker_code=src[:12000]),
                           temperature=0.0)
        kind = str(result.get("kind", "")).lower()
        if kind not in ("token", "float", "special"):
            raise ValueError(f"kind lạ: {kind!r}")
        eps = float(result.get("eps") or 0.0) if kind == "float" else 0.0
        if kind == "float" and eps <= 0:
            eps = 1e-6
        return kind, eps
    except Exception:
        return classify_checker_regex(src)


# --------------------------------------------------------------------------- #
# Nạp dữ liệu
# --------------------------------------------------------------------------- #

_ID_CLEAN = re.compile(r"[^A-Za-z0-9_]")


def _norm_id(raw) -> str:
    """'1353:_F' -> '1353_F'. Chuẩn hóa id để ghép hai nguồn."""
    return _ID_CLEAN.sub("", str(raw or "").strip())


_I64_FMT = re.compile(r"%I64([dux])")


def _fix_i64(code: str) -> str:
    """
    TẠM THỜI, chỉ khi TCGEN_FIX_I64=1: `%I64d` → `%lld` trong oracle C/C++.

    `%I64d` là định dạng riêng của MSVC. Codeforces chạy Windows nên in đúng; glibc
    trong container Linux không hiểu nó và in rác. Đo trên 1088_E: 52/120 tệp đáp án
    của bộ tự sinh sai (in -1172691456 thay vì 9495000000000), kéo theo ~90 FP ở mọi
    bộ test. Chỉ đổi định dạng in, không đụng thuật toán; tắt biến môi trường là
    trở về nguyên bản trong đata.xlsx.
    """
    import os
    if os.environ.get("TCGEN_FIX_I64") != "1":
        return code
    return _I64_FMT.sub(lambda m: "%ll" + m.group(1), code)


def load_ground_truth(xlsx_path: str | Path) -> dict[str, str]:
    """Đọc `đata.xlsx` → {problem_id chuẩn hóa: mã nguồn oracle}."""
    import openpyxl

    wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    rows = ws.iter_rows(values_only=True)
    header = [str(h or "").strip().lower() for h in next(rows)]
    try:
        i_id = header.index("id")
        i_gt = next(i for i, h in enumerate(header) if "ground" in h)
    except (ValueError, StopIteration):
        raise RuntimeError(f"{xlsx_path}: cần hai cột 'id' và 'ground-truth', thấy {header}")

    out: dict[str, str] = {}
    for row in rows:
        pid, code = _norm_id(row[i_id]), row[i_gt]
        if pid and code and str(code).strip():
            out[pid] = str(code)
    wb.close()
    return out


@lru_cache(maxsize=1)
def _load_hf(dataset_dir: str):
    from datasets import load_from_disk
    return load_from_disk(dataset_dir)


def _to_submissions(raw: list, prefix: str, is_correct: bool) -> list[Submission]:
    subs = []
    for i, s in enumerate(raw or []):
        code = (s.get("code") or "").strip()
        lang = (s.get("language") or "").strip()
        if not code or lang.lower() not in LANG_ID:
            continue            # bỏ ngôn ngữ judge không chạy được
        subs.append(Submission(code=code, language=lang,
                               label=f"{prefix}_{i:03d}_{lang}", is_correct=is_correct))
    return subs


def load_problems(
        xlsx_path: str | Path,
        dataset_dir: str | Path,
        only_ids: list[str] | None = None,
) -> tuple[list[Problem], list[str]]:
    """
    Ghép xlsx + dataset → (danh sách Problem, danh sách id không ghép được).

    Chỉ những bài có mặt ở CẢ HAI nguồn mới được đưa vào benchmark: xlsx cung cấp
    oracle, dataset cung cấp đề bài và hai tập bài nộp đã gán nhãn.
    """
    gt = load_ground_truth(xlsx_path)
    if only_ids:
        wanted = {_norm_id(x) for x in only_ids}
        gt = {k: v for k, v in gt.items() if k in wanted}

    ds = _load_hf(str(dataset_dir))
    index = {_norm_id(pid): i for i, pid in enumerate(ds["id"])}

    problems, missing = [], []
    for pid, oracle in gt.items():
        i = index.get(pid)
        if i is None:
            missing.append(pid)
            continue
        row = ds[i]
        kind, eps = classify_checker(row.get("checker", ""))
        problems.append(Problem(
            id=pid,
            title=row.get("title") or pid,
            description=row.get("description") or "",
            oracle_code=_fix_i64(oracle),
            time_limit_ms=int(row.get("time_limit") or 1000),
            memory_limit_mb=int(row.get("memory_limit") or 256),
            checker_kind=kind,
            checker_eps=eps,
            correct=_to_submissions(row.get("correct_submissions"), "correct", True),
            incorrect=_to_submissions(row.get("incorrect_submissions"), "incorrect", False),
        ))

    problems.sort(key=lambda p: p.id)
    return problems, sorted(missing)
