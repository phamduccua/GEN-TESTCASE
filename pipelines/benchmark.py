"""
Tầng đánh giá benchmark — chấm các bài nộp đã gán nhãn trên bộ test do pipeline
sinh ra, rồi quy về ma trận nhầm lẫn (confusion matrix).

QUY ƯỚC NHÃN (quan trọng — mọi số liệu đều đọc theo quy ước này):

  "positive" = bộ test PHÁT HIỆN được một bài nộp sai.

    TP  bài nộp SAI     bị bộ test loại        → bắt đúng lỗi
    FN  bài nộp SAI     vẫn qua hết test       → BỎ SÓT lỗi (test yếu)
    TN  bài nộp ĐÚNG    qua hết test           → không báo động giả
    FP  bài nộp ĐÚNG    bị bộ test loại        → BÁO ĐỘNG GIẢ (test sinh input
                                                  sai đặc tả, hoặc bài có nhiều
                                                  đáp án hợp lệ)

  precision = TP/(TP+FP)   recall = TP/(TP+FN)   accuracy = (TP+TN)/tổng

LƯU Ý KHI VIẾT BÁO CÁO: quy ước này NGƯỢC với CodeContests+, vốn lấy lớp dương
tính là bài nộp ĐÚNG (khi đó TP↔TN và FP↔FN hoán đổi cho nhau). Phải nói rõ quy
ước trong bài viết, nếu không người đọc đối chiếu số với paper đó sẽ hiểu ngược.

FP là chỉ số sức khỏe quan trọng nhất: FP > 0 nghĩa là generator đã sinh input
vi phạm ràng buộc, hoặc bài cần special judge. Mỗi FP đều được ghi lại kèm test
đã gây ra nó để truy vết.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .dataset import Problem, Submission
from .execution import run_solver, run_batch, BATCH_MAX

# --------------------------------------------------------------------------- #
# So sánh đầu ra
# --------------------------------------------------------------------------- #

def outputs_equal(expected: str, actual: str, kind: str = "token", eps: float = 0.0) -> bool:
    """
    So sánh đầu ra theo đúng ngữ nghĩa checker của bài.

    token : so từng token sau khi tách khoảng trắng (tương đương ncmp/wcmp/fcmp)
    float : so số thực với sai số tuyệt đối HOẶC tương đối <= eps (rcmp/dcmp)
    """
    exp, act = expected.split(), actual.split()
    if len(exp) != len(act):
        return False

    if kind != "float":
        return exp == act

    for e, a in zip(exp, act):
        if e == a:
            continue
        try:
            fe, fa = float(e), float(a)
        except ValueError:
            return False
        if abs(fe - fa) <= eps or abs(fe - fa) <= eps * max(abs(fe), abs(fa)):
            continue
        return False
    return True


# --------------------------------------------------------------------------- #
# Chấm một bài nộp trên toàn bộ test
# --------------------------------------------------------------------------- #

@dataclass
class Testcase:
    name: str          # "positive/00_chain/input_2.txt"
    input: str
    expected: str
    # Đường dẫn file trên host. Máy chấm cục bộ dùng chúng để đọc THẲNG từ đĩa
    # thay vì nhận nội dung qua JSON — với bộ test 1 GB thì đó là khác biệt giữa
    # vài phút và hơn một giờ. Rỗng nghĩa là test chỉ có trong bộ nhớ (test mẫu).
    input_path: str = ""
    expected_path: str = ""


# Những trạng thái này KHÔNG phải phán quyết của bộ test mà là hỏng hạ tầng:
# bài không biên dịch được trên máy chấm, hoặc judge không phản hồi. Tính chúng
# vào ma trận là gian lận theo cả hai chiều — bài sai sẽ thành TP miễn phí mà
# bộ test không hề "bắt" được gì, bài đúng sẽ thành FP oan. Loại hẳn ra và báo
# cáo riêng.
UNMEASURABLE = (
    "Compilation Error",
    "Submission Error",
    "System Error",
    "Unsupported Language",
    "Internal Error",
    "Exec Format Error",
)

# Loại-trừ BỔ SUNG bật theo cờ (mặc định RỖNG — không đổi hành vi gốc), và CHỈ áp
# cho bài nộp ĐÚNG (xem Verdict.measurable).
#
# Vì sao chỉ bên correct: bài SAI crash trên test khó là TP THẬT (bộ test bắt
# được nó) — phải giữ, nếu không kill-rate tụt oan. Bài ĐÚNG crash gần như luôn là
# test bẩn / khác môi trường (ví dụ lỗi định dạng khoảng trắng làm Python vỡ),
# tính thành FP là oan cho bộ test — nên loại ra hợp lý hơn. Bất đối xứng này là
# lựa chọn phương pháp luận có chủ đích, phải báo cáo kèm.
_EXTRA_UNMEASURABLE: set = set()


def set_extra_unmeasurable(statuses) -> None:
    """Cấu hình các tiền tố trạng thái bị loại thêm khỏi ma trận, CHỈ cho bài nộp đúng."""
    global _EXTRA_UNMEASURABLE
    _EXTRA_UNMEASURABLE = set(statuses or ())


@dataclass
class Verdict:
    label: str
    is_correct: bool           # nhãn ground-truth
    accepted: bool             # bộ test của ta có cho qua không
    status: str                # AC | WA | RE | TLE | ...
    failed_on: str = ""        # test đầu tiên làm nó rớt
    tests_run: int = 0

    @property
    def measurable(self) -> bool:
        if any(self.status.startswith(s) for s in UNMEASURABLE):
            return False
        # Loại-trừ bổ sung (vd Runtime Error) CHỈ áp cho bài nộp ĐÚNG: bài đúng
        # crash là test bẩn/môi trường → không tính FP. Bài SAI crash là TP thật.
        if self.is_correct and any(self.status.startswith(s)
                                   for s in _EXTRA_UNMEASURABLE):
            return False
        return True

    @property
    def cell(self) -> str:
        """
        TP/TN/FP/FN, hoặc "EXCLUDED" khi bài nộp không đo được.

        Lớp dương tính là "bộ test bắt được lời giải sai". Nên loại được một lời
        giải sai là TP, còn để nó lọt qua là FN.
        """
        if not self.measurable:
            return "EXCLUDED"
        if not self.is_correct:
            return "FN" if self.accepted else "TP"
        return "TN" if self.accepted else "FP"


def judge_submission(sub: Submission, tests: list[Testcase], problem: Problem,
                     cpu_time_limit: float | None = None,
                     use_checker_hints: bool = False,
                     batch_size: int | None = None) -> Verdict:
    """
    Chạy một bài nộp trên lần lượt từng test, DỪNG NGAY ở test đầu tiên bị rớt.

    Dừng sớm là điều bắt buộc về chi phí: bài nộp sai thường rớt ở test đầu, nên
    tập incorrect (đông hơn) lại tốn ít lời gọi judge nhất.
    """
    lang_id = sub.language_id
    if lang_id is None:
        return Verdict(sub.label, sub.is_correct, accepted=False,
                       status="Unsupported Language")

    # Giới hạn thời gian và bộ nhớ PHẢI lấy từ chính bài toán. Trước đây `tl`
    # được tính ở đây rồi không truyền đi đâu cả, nên mọi bài nộp đều chạy với
    # mặc định 5.0s bất kể đề cho 1s hay 2s — lời giải sai vì quá chậm vẫn kịp
    # về đích và biến thành FN. Bộ nhớ thì cứng ở 64 MB trong khi đề cho 256 MB,
    # nên lời giải ĐÚNG bằng Java chết Runtime Error trên test lớn và thành FP.
    tl = cpu_time_limit if cpu_time_limit else max(1.0, problem.time_limit_ms / 1000.0 * 2.0)
    mem_kb = max(65536, problem.memory_limit_mb * 1024)

    # Mặc định KHÔNG dùng checker của tác giả: máy chấm chỉ so đầu ra của bài nộp
    # với expected_output do oracle sinh ra. checker_kind vẫn được ghi lại trong
    # result.json nhưng chỉ để chẩn đoán FP về sau, không tham gia chấm.
    kind = problem.checker_kind if use_checker_hints else "token"
    eps = problem.checker_eps if use_checker_hints else 0.0

    # Gửi test theo KHỐI thay vì từng cái một.
    #
    # Judge0 nhận tối đa 20 submission mỗi lượt; đo trên máy chấm PTIT thì một
    # khối 12 đầu vào chạy 7.1s so với 29.1s khi gọi tuần tự — nhanh hơn 4 lần.
    # Khác biệt là số vòng khứ hồi HTTP, không phải số lần thực thi.
    #
    # Vẫn chia khối chứ không gửi hết một lần: bài nộp SAI thường rớt ngay test
    # đầu, nên dừng sớm ở mức khối giữ lại phần lớn khoản tiết kiệm đó. Bài nộp
    # ĐÚNG phải chạy hết mọi test nên hưởng trọn tốc độ batch — mà chính chúng
    # mới chiếm ~81% chi phí chấm.
    # Kích thước khối = trần batch của server (BATCH_MAX, chỉnh qua env
    # JUDGE_BATCH_MAX). Khối càng lớn càng ít vòng khứ hồi HTTP cho bài nộp ĐÚNG —
    # vốn phải chạy hết mọi test và chiếm ~81% chi phí. Bù lại, bài SAI dừng sớm ở
    # ranh giới khối nên khối lớn phí thêm chút compute trên các test sau chỗ rớt.
    bs = batch_size if batch_size else BATCH_MAX

    # Máy chấm cục bộ đọc test THẲNG TỪ ĐĨA qua volume mount, nên chỉ cần gửi
    # đường dẫn. Với bộ test cỡ GB, nhúng nội dung vào JSON cho từng bài nộp là
    # thứ biến 5 phút thành hơn một giờ. Kèm theo đó, runner tự so đáp án và DỪNG
    # ở test sai đầu tiên — khôi phục lại việc dừng sớm vốn mất khi cả loạt test
    # đi trong một lời gọi duy nhất.
    use_paths = (kind == "token"
                 and all(t.input_path and t.expected_path for t in tests)
                 and "stdin_paths" in inspect.signature(run_batch).parameters)

    done = 0
    for start in range(0, len(tests), bs):
        chunk = tests[start:start + bs]
        try:
            if use_paths:
                results = run_batch(
                    sub.judge_code, lang_id, [],
                    cpu_time_limit=tl, memory_limit_kb=mem_kb,
                    stdin_paths=[t.input_path for t in chunk],
                    expected_paths=[t.expected_path for t in chunk],
                    stop_on_fail=True)
            else:
                results = run_batch(sub.judge_code, lang_id, [t.input for t in chunk],
                                    cpu_time_limit=tl, memory_limit_kb=mem_kb)
        except Exception as e:
            return Verdict(sub.label, sub.is_correct, False,
                           f"System Error: {e}"[:120], chunk[0].name, done + 1)

        for tc, res in zip(chunk, results):
            done += 1
            if not res.get("ok", False):
                return Verdict(sub.label, sub.is_correct, False,
                               res.get("status", "Runtime Error"), tc.name, done)
            if not outputs_equal(tc.expected, res.get("stdout", ""), kind, eps):
                return Verdict(sub.label, sub.is_correct, False,
                               "Wrong Answer", tc.name, done)

    return Verdict(sub.label, sub.is_correct, True, "Accepted", "", len(tests))


def judge_pool(subs: list[Submission], tests: list[Testcase], problem: Problem,
               workers: int = 8, use_checker_hints: bool = False,
               progress: str = "") -> list[Verdict]:
    """
    Chấm song song một tập bài nộp (judge từ xa nên I/O-bound → thread pool).

    `progress` khác rỗng thì in tiến độ phần trăm ra stderr. Pha chấm là phần
    dài nhất sau khi sinh test xong — mỗi bài nộp đúng phải chạy hết mọi test —
    và trước đây nó im lặng hoàn toàn cho tới lúc xong, nên không phân biệt được
    "đang chạy" với "treo".
    """
    if not subs or not tests:
        return []

    out: list[Verdict | None] = [None] * len(subs)
    done = 0
    total = len(subs)
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {
            ex.submit(judge_submission, s, tests, problem,
                      use_checker_hints=use_checker_hints): i
            for i, s in enumerate(subs)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            out[i] = fut.result()
            done += 1
            if progress:
                el = time.time() - t0
                # ETA suy từ nhịp thực tế đã đo, không phải ước lượng tiên nghiệm.
                eta = el / done * (total - done)
                print(f"\r    {progress}: {done}/{total} ({done * 100 // total}%) "
                      f"— {el:.0f}s, còn ~{eta:.0f}s   ",
                      end="", file=sys.stderr, flush=True)
        if progress:
            print(f"\r    {progress}: {total}/{total} (100%) — {time.time() - t0:.0f}s"
                  f"{' ' * 20}", file=sys.stderr, flush=True)

    return [v for v in out if v is not None]


# --------------------------------------------------------------------------- #
# Kiểm chứng oracle
# --------------------------------------------------------------------------- #

def verify_oracle(problem: Problem, sample_in: str, sample_out: str) -> dict:
    """
    Chạy oracle của tác giả (cột `ground-truth` trong xlsx) trên test mẫu in
    trong đề và đối chiếu với đáp án mẫu.

    Đây là điều kiện tiên quyết của toàn bộ benchmark: MỌI expected_output đều do
    oracle này sinh ra, nên nếu nó sai — hoặc chỉ đơn giản là đọc/ghi khác định
    dạng của đề — thì tất cả TP/TN/FP/FN phía sau đều vô nghĩa mà pipeline vẫn
    chạy trơn tru và không báo gì. Kiểm tra trước khi tiêu ngân sách LLM.

    Trả về {"status": ok|mismatch|error|no_sample, ...}.
    """
    if not sample_in.strip() or not sample_out.strip():
        return {"status": "no_sample",
                "note": "không có test mẫu để đối chiếu nên KHÔNG kết luận được gì về "
                        "oracle — khác hẳn 'ok'. Kiểm tra constraints.json: nếu có "
                        "trường _error thì là lỗi trích xuất, không phải đề thiếu sample"}

    try:
        res = run_solver(problem.oracle_code, problem.oracle_language_id,
                         sample_in, label="oracle")
    except Exception as e:
        return {"status": "error", "detail": f"{type(e).__name__}: {e}"[:200]}

    if not res.get("ok", False):
        return {"status": "error", "detail": res.get("status", "?"),
                "stderr": (res.get("stderr") or "")[:300]}

    got = res.get("stdout", "")
    if outputs_equal(sample_out, got, "token"):
        return {"status": "ok", "time": res.get("time", 0.0)}

    # Lệch đáp án mẫu có HAI nguyên nhân hoàn toàn khác nhau, và gộp chúng lại
    # là sai lầm về diễn giải:
    #   * bài có nhiều đáp án hợp lệ  → oracle vẫn có thể hoàn toàn ĐÚNG, chỉ là
    #     nó chọn một đáp án hợp lệ khác. Ta không chấm được vì đã bỏ checker,
    #     chứ không phải vì dữ liệu hỏng.
    #   * bài chỉ có một đáp án đúng  → oracle nghi sai thật, đây mới là lỗi dữ liệu.
    # checker_kind của tác giả không tham gia chấm điểm, nhưng chính ở đây nó
    # phân biệt được hai ca trên.
    multi_answer = problem.checker_kind == "special"
    return {
        "status": "mismatch",
        "likely_cause": "multiple_valid_answers" if multi_answer else "oracle_suspect",
        "sample_input": sample_in[:300],
        "expected": sample_out[:300],
        "got": got[:300],
        "note": ("đề chấp nhận nhiều đáp án — oracle có thể vẫn ĐÚNG, chỉ là không "
                 "chấm được bằng so khớp chuỗi sau khi bỏ checker")
                if multi_answer else
                ("đề chỉ có một đáp án đúng mà oracle ra khác đáp án mẫu — "
                 "nghi oracle sai thật, cần xem lại cột ground-truth"),
    }


# --------------------------------------------------------------------------- #
# Cổng lọc bằng test mẫu của đề bài
# --------------------------------------------------------------------------- #

def sample_gate(subs: list[Submission], sample_in: str, sample_out: str,
                problem: Problem, workers: int = 8) -> dict[str, bool]:
    """
    Chạy mọi bài nộp trên ĐÚNG test mẫu in trong đề, trả về {label: có qua không}.

    Đây là phép đo tính tái lập của môi trường, không phải phép đo chất lượng test.
    Một bài nộp được dataset gán nhãn ĐÚNG thì theo định nghĩa đã qua toàn bộ test
    chính thức trên judge gốc; nếu nó trượt ngay test mẫu ở môi trường của ta thì
    lỗi nằm ở môi trường chứ không phải ở bộ test ta sinh ra. Các ca hay gặp:
      * guard gỡ lỗi `if (System.getProperty("ONLINE_JUDGE") == null)` → đọc
        input.txt thay vì stdin và im lặng in ra rỗng;
      * thư viện không có trên máy chấm (javafx, __builtin_ mở rộng của GCC);
      * khác biệt phiên bản trình biên dịch.
    Những bài như vậy bị loại khỏi ma trận thay vì bị tính thành FP oan.

    Với bài nộp SAI, trượt test mẫu lại là chuyện bình thường — kết quả được giữ
    nguyên và chỉ dùng để tính `caught_by_sample` (xem confusion_extra).
    """
    if not sample_in.strip():
        return {}
    tc = [Testcase("sample", sample_in, sample_out)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        verdicts = list(ex.map(lambda s: judge_submission(s, tc, problem), subs))
    return {v.label: v.accepted for v in verdicts}


# --------------------------------------------------------------------------- #
# Ma trận nhầm lẫn
# --------------------------------------------------------------------------- #

def confusion(verdicts: list[Verdict]) -> dict:
    """Danh sách verdict → {TP, TN, FP, FN} + precision/recall/F1/accuracy."""
    cm = {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "EXCLUDED": 0}
    for v in verdicts:
        cm[v.cell] += 1
    excluded = cm.pop("EXCLUDED")

    tp, tn, fp, fn = cm["TP"], cm["TN"], cm["FP"], cm["FN"]
    total = tp + tn + fp + fn

    def _div(a: int, b: int) -> float:
        return round(a / b, 4) if b else 0.0

    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    return {
        **cm,
        "total": total,
        "excluded": excluded,          # compile error / judge lỗi — không tính vào đâu cả
        "precision": precision,
        "recall": recall,
        "f1": round(2 * precision * recall / (precision + recall), 4)
              if (precision + recall) else 0.0,
        "accuracy": _div(tp + tn, total),
        # recall còn gọi là kill-rate: tỷ lệ bài nộp sai bị bộ test loại
        "kill_rate": recall,
        # tỷ lệ bài nộp đúng bị loại oan — 0.0 là bắt buộc với bộ test hợp lệ
        "false_alarm_rate": _div(fp, fp + tn),
    }


def aggregate(per_problem: list[dict]) -> dict:
    """
    Gộp kết quả nhiều bài theo hai cách, vì chúng trả lời hai câu hỏi khác nhau:

      micro — cộng dồn TP/TN/FP/FN của mọi bài nộp. Bài nào nhiều submission thì
              ảnh hưởng nhiều hơn. Đây là số liệu chính.
      macro — trung bình các chỉ số theo từng bài, mỗi bài một phiếu ngang nhau.
    """
    usable = [p for p in per_problem if p.get("status") == "ok"]
    micro = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    excluded = 0
    for p in usable:
        for k in micro:
            micro[k] += p["confusion"][k]
        excluded += p["confusion"].get("excluded", 0)

    tp, tn, fp, fn = micro["TP"], micro["TN"], micro["FP"], micro["FN"]
    total = tp + tn + fp + fn

    def _div(a, b):
        return round(a / b, 4) if b else 0.0

    p_, r_ = _div(tp, tp + fp), _div(tp, tp + fn)
    beyond = sum(p["confusion"].get("TP_beyond_sample", 0) for p in usable)
    by_sample = sum(p["confusion"].get("TP_caught_by_sample", 0) for p in usable)

    micro.update({
        "total": total,
        "excluded": excluded,
        # Lời giải SAI bị bắt (= TP) mà test mẫu trong đề KHÔNG bắt được.
        "TP_beyond_sample": beyond,
        "TP_caught_by_sample": by_sample,
        "added_value": round(beyond / tp, 4) if tp else 0.0,
        "precision": p_, "recall": r_,
        "f1": round(2 * p_ * r_ / (p_ + r_), 4) if (p_ + r_) else 0.0,
        "accuracy": _div(tp + tn, total),
        "kill_rate": r_,
        "false_alarm_rate": _div(fp, fp + tn),
    })

    keys = ("precision", "recall", "f1", "accuracy", "kill_rate", "false_alarm_rate")
    macro = {k: round(sum(p["confusion"][k] for p in usable) / len(usable), 4)
             for k in keys} if usable else {k: 0.0 for k in keys}

    by_status: dict[str, int] = {}
    for p in per_problem:
        by_status[p.get("status", "?")] = by_status.get(p.get("status", "?"), 0) + 1

    # FP (lời giải ĐÚNG bị loại oan) quy theo loại checker gốc. Ta KHÔNG dùng
    # checker để chấm, nhưng phân bố này cho biết FP đến từ đâu: dồn vào nhóm
    # "special" nghĩa là bài có nhiều đáp án hợp lệ chứ generator không sai.
    fp_by_checker: dict[str, int] = {}
    for p in usable:
        if p["confusion"]["FP"]:
            k = p.get("checker_kind", "?")
            fp_by_checker[k] = fp_by_checker.get(k, 0) + p["confusion"]["FP"]

    return {
        "problems_total": len(per_problem),
        "problems_scored": len(usable),
        "problems_by_status": by_status,
        "fp_by_checker_kind": fp_by_checker,
        "micro": micro,
        "macro": macro,
        "problems_with_false_alarm": sorted(
            p["id"] for p in usable if p["confusion"]["FP"] > 0
        ),
    }


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
