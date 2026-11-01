"""
Giao thức đánh giá theo ĐỒNG THUẬN S+ (kiểu CodeContests+ / CodeContests-O).

Không có oracle nào được tin tuyệt đối. Với mỗi test:

  1. Chạy mọi lời giải ĐÚNG đã biết (S+) → gom output thành các cụm tương đương.
  2. Cụm lớn nhất là đáp án chuẩn NẾU nó chiếm ít nhất MIN_AGREEMENT (75%) các lần
     chạy thành công và có ít nhất `min_support` phiếu. Không đạt → test "mơ hồ"
     (thường là input vi phạm ràng buộc khiến các lời giải đúng rơi vào hành vi
     không xác định) → bị bỏ khỏi bộ test và tính vào tỉ lệ test không hợp lệ.
  3. S+ lệch đa số trên bộ THAM CHIẾU bị coi là gán nhãn sai / không tái lập được
     trong môi trường của ta → loại khỏi pool. Bộ tham chiếu khi đánh giá bộ test
     X = test mẫu của đề + mọi bộ KHÁC X (lọc chéo). Lọc trên chính X thì mọi S+
     còn lại đều qua X và TPR(X) = 1 theo định nghĩa — vô nghĩa.

Chỉ số (lớp dương = lời giải ĐÚNG, cùng quy ước CodeContests+/CodeContests-O —
NGƯỢC với pipelines/benchmark.py):

  TPR = |S+ qua mọi test hợp lệ| / |S+|            (độ trung thực, fidelity)
  TNR = |S− rớt ít nhất một test hợp lệ| / |S−|    (độ phân biệt, discriminability)

Module này THUẦN: không chạy gì, không đọc đĩa — mọi thứ test được không cần Docker.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from .benchmark import outputs_equal

# Mã một ký tự cho từng ô ma trận.
PASS, WA, TLE, RE, MLE, OTHER = "A", "W", "T", "R", "M", "X"


@dataclass(frozen=True)
class RunResult:
    """Một lần chạy (bài nộp × test). `stdout` = None khi output quá lớn để giữ lại."""
    status: str
    ok: bool
    digest: str = ""
    stdout: str | None = None

    @classmethod
    def from_json(cls, d: dict | list) -> "RunResult":
        if isinstance(d, list):                     # dạng gọn lưu trong jsonl
            status, ok, digest, stdout = (list(d) + [None] * 4)[:4]
            return cls(status or "", bool(ok), digest or "", stdout)
        return cls(d.get("status", ""), bool(d.get("ok")), d.get("digest", ""), d.get("stdout"))

    def to_json(self) -> list:
        return [self.status, self.ok, self.digest, self.stdout]


def token_digest(text: str) -> str:
    """Băm output chuẩn hoá theo token — TRÙNG KHỚP với docker/runner.py (tách theo byte)."""
    return hashlib.sha256(b" ".join(text.encode("utf-8", "replace").split())).hexdigest()[:32]


def known_answer(text: str) -> "Consensus":
    """Đáp án đã biết chắc (test mẫu trong đề) — không cần bỏ phiếu."""
    return Consensus("ok", expected=RunResult("Accepted", True, token_digest(text), text))


def status_code(status: str) -> str:
    s = (status or "").lower()
    if "time limit" in s:                  # KHÔNG phải "time": "Runtime Error" chứa "time"
        return TLE
    if "memory" in s:
        return MLE
    if "runtime" in s or "nzec" in s or "signal" in s:
        return RE
    return OTHER


def same_output(a: RunResult, b: RunResult, kind: str = "token", eps: float = 0.0) -> bool:
    """
    Hai output có tương đương không. Bài so số thực cần cả hai stdout (so theo eps);
    còn lại so digest token — runner băm output đã chuẩn hoá khoảng trắng.
    """
    if kind == "float" and a.stdout is not None and b.stdout is not None:
        return outputs_equal(a.stdout, b.stdout, "float", eps)
    if a.digest and b.digest:
        return a.digest == b.digest
    if a.stdout is not None and b.stdout is not None:
        return outputs_equal(a.stdout, b.stdout, "token")
    return False


@dataclass
class Consensus:
    status: str                      # "ok" | "no_majority" | "no_valid"
    expected: RunResult | None = None
    support: int = 0                 # số S+ thuộc cụm đa số
    n_ok: int = 0                    # số S+ chạy thành công trên test này
    n_clusters: int = 0

    @property
    def valid(self) -> bool:
        return self.status == "ok"


# Tỉ lệ S+ tối thiểu phải đồng ý thì test mới hợp lệ. Trước 16/10/2026 là "quá nửa":
# 1011_C có test vi phạm cam kết của đề về ĐÁP ÁN (≤ 10^9) → 52% S+ in số khổng lồ,
# 48% in -1; test vẫn "hợp lệ" và 68/146 S+ bị tính WA oan. Gần nửa số lời giải đúng
# bất đồng nghĩa là test hỏng, không phải nửa số lời giải đúng cùng sai.
MIN_AGREEMENT = 0.75


def majority(results: list[RunResult], kind: str = "token", eps: float = 0.0,
             min_support: int = 2, min_agreement: float = MIN_AGREEMENT) -> Consensus:
    """
    Đáp án đa số của các S+ trên MỘT test.

    Chỉ các lần chạy thành công được bỏ phiếu: lời giải Python đúng nhưng TLE trên
    test lớn không được phép chặn đồng thuận — nó vẫn bị tính là rớt test đó khi
    đo TPR. Hoà phiếu giữa hai cụm lớn nhất → không có đa số.
    """
    ok = [r for r in results if r.ok]
    if not ok:
        return Consensus("no_valid")
    clusters: list[list[RunResult]] = []
    for r in ok:
        for c in clusters:
            if same_output(c[0], r, kind, eps):
                c.append(r)
                break
        else:
            clusters.append([r])
    clusters.sort(key=len, reverse=True)
    best = clusters[0]
    if len(best) * 2 <= len(ok) or len(best) < min_agreement * len(ok) or len(best) < min_support:
        return Consensus("no_majority", support=len(best), n_ok=len(ok),
                         n_clusters=len(clusters))
    return Consensus("ok", expected=best[0], support=len(best), n_ok=len(ok),
                     n_clusters=len(clusters))


def cell(r: RunResult, c: Consensus, kind: str = "token", eps: float = 0.0) -> str:
    """Ô ma trận của một lần chạy so với đáp án đồng thuận ('' nếu test không hợp lệ)."""
    if not c.valid:
        return ""
    if not r.ok:
        return status_code(r.status)
    return PASS if same_output(r, c.expected, kind, eps) else WA


# --------------------------------------------------------------------------- #
# Ma trận một bộ test
# --------------------------------------------------------------------------- #

@dataclass
class SuiteMatrix:
    """
    Kết quả của MỘT bộ test trên MỘT bài: đồng thuận từng test + ô của mọi bài nộp.

    rows[label] là chuỗi ô cùng độ dài với `tests`; ô '' (test không hợp lệ) được
    thay bằng '-' để chuỗi vẫn thẳng hàng.
    """
    suite: str
    tests: list[str]
    consensus: list[Consensus]
    rows: dict[str, str] = field(default_factory=dict)

    @property
    def valid_idx(self) -> list[int]:
        return [j for j, c in enumerate(self.consensus) if c.valid]

    def passes_all(self, label: str) -> bool:
        row = self.rows[label]
        return all(row[j] == PASS for j in self.valid_idx)


def build_matrix(suite: str, tests: list[str],
                 runs: dict[str, list[RunResult]], positives: set[str],
                 kind: str = "token", eps: float = 0.0, min_support: int = 2,
                 answers: list[str] | None = None) -> SuiteMatrix:
    """
    `runs[label][j]` = kết quả của bài nộp `label` trên test j. Đồng thuận chỉ lấy
    từ các nhãn trong `positives`. `answers` (nếu có) là đáp án đã biết của từng
    test — dùng cho test mẫu của đề thay vì bỏ phiếu.
    """
    if answers is not None:
        cons = [known_answer(a) for a in answers]
    else:
        voters = [l for l in runs if l in positives]
        cons = [majority([runs[l][j] for l in voters], kind, eps, min_support)
                for j in range(len(tests))]
    m = SuiteMatrix(suite, tests, cons)
    for label, rs in runs.items():
        m.rows[label] = "".join(cell(r, c, kind, eps) or "-" for r, c in zip(rs, cons))
    return m


def clean_positives(positives: list[str], reference: list[SuiteMatrix]) -> tuple[list[str], dict]:
    """
    Loại S+ lệch đa số trên các bộ THAM CHIẾU. Trả (giữ lại, {nhãn: lý do}).

    Lý do ghi bộ + test đầu tiên bị lệch để truy vết (gán nhãn sai trong dataset
    hay khác môi trường: Python chậm, thư viện thiếu...).
    """
    kept, removed = [], {}
    for label in positives:
        why = None
        for m in reference:
            row = m.rows.get(label)
            if row is None:
                continue
            j = next((j for j in m.valid_idx if row[j] != PASS), None)
            if j is not None:
                why = f"{m.suite}:{m.tests[j]}:{row[j]}"
                break
        if why:
            removed[label] = why
        else:
            kept.append(label)
    return kept, removed


def suite_metrics(m: SuiteMatrix, positives: list[str], negatives: list[str],
                  negatives_past_samples: list[str] | None = None) -> dict:
    """
    TPR/TNR của một bộ test trên một bài.

    `negatives_past_samples` — các S− qua được test mẫu của đề. TNR trên nhóm này
    đo đúng phần bộ test LÀM THÊM được: S− sai ngay test mẫu thì bộ nào cũng bắt.
    """
    pos = [l for l in positives if l in m.rows]
    neg = [l for l in negatives if l in m.rows]
    tp = sum(m.passes_all(l) for l in pos)
    tn = sum(not m.passes_all(l) for l in neg)
    out = {
        "n_tests": len(m.tests),
        "n_valid_tests": len(m.valid_idx),
        "invalid_test_rate": round(1 - len(m.valid_idx) / len(m.tests), 4) if m.tests else 0.0,
        "n_pos": len(pos), "n_neg": len(neg), "TP": tp, "TN": tn,
        "TPR": tp / len(pos) if pos else None,
        "TNR": tn / len(neg) if neg else None,
    }
    if negatives_past_samples is not None:
        hard = [l for l in negatives_past_samples if l in m.rows]
        out["n_neg_hard"] = len(hard)
        out["TNR_hard"] = (sum(not m.passes_all(l) for l in hard) / len(hard)) if hard else None
    return out


# --------------------------------------------------------------------------- #
# Thống kê tổng hợp
# --------------------------------------------------------------------------- #

def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(values: list[float], iters: int = 5_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float] | None:
    """Khoảng tin cậy percentile bootstrap cho trung bình (lấy mẫu lại theo BÀI)."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def paired_bootstrap(a: list[float], b: list[float], iters: int = 5_000,
                     seed: int = 0) -> dict:
    """
    So hai phương pháp trên CÙNG tập bài: trung bình hiệu a−b, CI 95%, và p hai
    phía (tỉ lệ mẫu bootstrap có hiệu đổi dấu, nhân 2).
    """
    d = [x - y for x, y in zip(a, b)]
    if not d:
        return {"n": 0}
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    mean = sum(d) / n
    flip = sum(1 for x in means if (x <= 0 if mean > 0 else x >= 0)) / iters
    return {"n": n, "mean_diff": mean,
            "ci95": (means[int(iters * 0.025)], means[int(iters * 0.975) - 1]),
            "p_two_sided": min(1.0, 2 * flip)}


def aggregate(per_problem: dict[str, dict], metric: str) -> dict:
    """Macro (trung bình theo bài, như CodeContests-O báo cáo) + CI bootstrap."""
    vals = [r[metric] for r in per_problem.values() if r.get(metric) is not None]
    ci = bootstrap_ci(vals)
    return {"n_problems": len(vals), "macro": _mean(vals),
            "ci95": list(ci) if ci else None}
