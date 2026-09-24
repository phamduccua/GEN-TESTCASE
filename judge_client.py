"""
Client gọi máy chấm Judge0 (PTIT) để chạy code và sinh output từ input.

Dùng cho pipeline sinh testcase: sau khi generator tạo ra input, ta đưa input đó
qua solution code (do người dùng cung cấp) để lấy expected output.
"""

import os
import sys
import base64
import random
import time

import requests

JUDGE0_API_RUN = "https://mba.ptit.edu.vn/judger1"
JUDGE_KEY = ""

JUDGE0_HEADERS = {
    "X-RapidAPI-Key": JUDGE_KEY,
    "X-RapidAPI-Host": "judge0-ce.p.rapidapi.com",
    "Content-Type": "application/json",
}

# Một số language_id thông dụng của Judge0
LANG = {
    "python": 71,
    "cpp": 54,
    "c": 50,
    "java": 62,
}

# Judge0 gọi g++ KHÔNG kèm -std, mà GCC 9.2 mặc định là gnu++14. Mọi bài nộp
# dùng cấu trúc C++17 (structured bindings, std::gcd, if constexpr, ...) đều chết
# ở bước biên dịch — trong khi Codeforces biên dịch bằng GNU++17 -O2. Không đặt
# cờ này thì phần lớn bài nộp C++ hiện đại biến thành Compilation Error và số
# liệu benchmark hỏng.
#
# -O2 cũng bắt buộc chứ không phải tối ưu vặt: thiếu nó, code sinh ra chậm
# 3-10 lần và test hiệu năng sẽ giết cả những lời giải ĐÚNG (sinh ra FP giả).
_CPP_IDS = {52, 53, 54, 76}
_C_IDS = {48, 49, 50, 75}

DEFAULT_COMPILER_OPTIONS = {
    **{i: "-std=gnu++17 -O2" for i in _CPP_IDS},
    **{i: "-std=gnu11 -O2" for i in _C_IDS},
}


def default_compiler_options(language_id: int) -> str:
    """Cờ biên dịch khớp với môi trường Codeforces cho ngôn ngữ tương ứng."""
    return DEFAULT_COMPILER_OPTIONS.get(language_id, "")


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


def _b64d(s) -> str:
    if not s:
        return ""
    return base64.b64decode(s).decode("utf-8", errors="replace")


# Số submission tối đa mỗi lần POST batch. Judge0 mặc định chặn ở 20
# (MAX_SUBMISSION_BATCH_SIZE) nên để mặc định 20 cho an toàn. Server nào nới trần
# thì đặt env JUDGE_BATCH_MAX cao hơn. Đặt cao hơn trần THẬT của server sẽ khiến
# POST bị từ chối và run_batch lùi về tuần tự (chậm), nên phải khớp cấu hình server.
BATCH_MAX = int(os.getenv("JUDGE_BATCH_MAX", "20"))
BATCH_POLL_INTERVAL = 0.3
BATCH_POLL_TIMEOUT = 120

# Chỉ cảnh báo fallback tuần tự MỘT lần cho cả lượt chạy, khỏi spam mỗi khối.
_BATCH_WARNED = False

# Máy chấm nào không bật /submissions/batch thì mỗi khối lại đốt một POST hỏng
# trước khi lùi tuần tự. Sau lần hỏng đầu tiên, tắt hẳn batch cho cả tiến trình.
# Đặt JUDGE_NO_BATCH=1 để bỏ qua batch ngay từ đầu.
_BATCH_DISABLED = os.getenv("JUDGE_NO_BATCH", "0") == "1"

# Thử lại khi máy chấm từ chối tạm thời (429 / 5xx / đứt kết nối). Chạy nhiều
# luồng thì 429 là chuyện thường; không retry thì bài nộp đó bị loại khỏi ma trận
# nhầm lẫn và số liệu benchmark hỏng âm thầm.
SUBMIT_RETRIES = 4
SUBMIT_BACKOFF = 1.5

# Trần CỨNG của máy chấm. Đo trực tiếp trên mba.ptit.edu.vn/judger1:
#   cpu_time_limit > 15.0    -> HTTP 422 {"cpu_time_limit":["must be <= 15.0"]}
#   memory_limit  > 512000   -> HTTP 422 {"memory_limit":["must be <= 512000"]}
# Vượt trần thì submission bị TỪ CHỐI thẳng, không phải chấm ra kết quả xấu — nên
# phải kẹp ở đây, một chỗ, để mọi lời gọi (generator, validator, chấm bài) đều an
# toàn thay vì mỗi nơi tự nhớ. Server khác thì chỉnh bằng env.
MAX_CPU_TIME_LIMIT = float(os.getenv("JUDGE_MAX_CPU_TIME", "15"))
MAX_MEMORY_LIMIT_KB = int(os.getenv("JUDGE_MAX_MEMORY_KB", "512000"))


def _clamp_limits(cpu_time_limit: float, memory_limit_kb: int) -> tuple[float, int]:
    """Kẹp giới hạn về trần server. Trả (cpu_time_limit, memory_limit_kb) hợp lệ."""
    return (min(float(cpu_time_limit), MAX_CPU_TIME_LIMIT),
            min(int(memory_limit_kb), MAX_MEMORY_LIMIT_KB))


def run_batch(code: str, language_id: int, stdins: list[str],
              cpu_time_limit: float = 5.0, memory_limit_kb: int = 65536,
              compiler_options: str | None = None,
              timeout: int = 120) -> list[dict]:
    """
    Chấm MỘT bài nộp trên NHIỀU đầu vào bằng một lượt gửi.

    Judge0 có endpoint /submissions/batch nhận tối đa 20 submission mỗi lần và
    trả về danh sách token; ta chờ tới khi tất cả chạy xong rồi lấy kết quả.

    Đo trên máy chấm PTIT với 10 đầu vào: batch 6.5s so với tuần tự 21.7s —
    nhanh hơn 3.3 lần. Khác biệt là số vòng khứ hồi HTTP, không phải số lần thực
    thi, nên tiết kiệm thời gian chờ chứ không giảm tải máy chấm.

    Trả về danh sách kết quả CÙNG THỨ TỰ với `stdins`, mỗi phần tử có cùng cấu
    trúc như run_solution.
    """
    global _BATCH_WARNED, _BATCH_DISABLED

    if not stdins:
        return []

    cpu_time_limit, memory_limit_kb = _clamp_limits(cpu_time_limit, memory_limit_kb)
    opts = default_compiler_options(language_id) if compiler_options is None \
        else compiler_options

    results: list[dict] = []
    for start in range(0, len(stdins), BATCH_MAX):
        chunk = stdins[start:start + BATCH_MAX]

        # Batch đã được xác định là không dùng được (endpoint tắt, hoặc JUDGE_NO_BATCH=1)
        # → đi thẳng tuần tự, khỏi đốt thêm một POST hỏng cho mỗi khối.
        if _BATCH_DISABLED:
            results.extend(run_solution(code, language_id, s, cpu_time_limit,
                                        memory_limit_kb, compiler_options=opts)
                           for s in chunk)
            continue

        payload = {"submissions": [
            {
                "source_code": _b64(code),
                "language_id": language_id,
                "stdin": _b64(s),
                "cpu_time_limit": cpu_time_limit,
                "memory_limit": memory_limit_kb,
                **({"compiler_options": opts} if opts else {}),
            } for s in chunk
        ]}

        # Máy chấm PTIT thỉnh thoảng trả HTTP 500 THÂN RỖNG cho MỌI endpoint (đo
        # được: cùng payload lúc 201, lúc 500). Đó là quá tải tạm thời, không phải
        # batch hỏng — nên phải thử lại y như run_solution, thay vì lùi tuần tự
        # (càng nhiều request càng làm server ngộp thêm).
        res = None
        tokens = None
        last_exc: Exception | None = None
        for attempt in range(SUBMIT_RETRIES):
            try:
                res = requests.post(
                    f"{JUDGE0_API_RUN}/submissions/batch?base64_encoded=true",
                    json=payload, headers=JUDGE0_HEADERS, timeout=timeout)
                if res.status_code != 201:
                    # 422 = payload sai (vượt trần cpu/memory), thân nói rõ trường nào.
                    raise RuntimeError(f"HTTP {res.status_code}: {res.text[:200]}")
                tokens = [x["token"] for x in res.json()]
                break
            except Exception as e:
                last_exc = e
                sc = getattr(res, "status_code", None) if res is not None else None
                # 4xx là lỗi payload — thử lại vô ích, thoát ngay.
                if sc is not None and 400 <= sc < 500:
                    break
                if attempt < SUBMIT_RETRIES - 1:
                    time.sleep(SUBMIT_BACKOFF * (2 ** attempt) + random.uniform(0, 0.5))

        if tokens is None:
            e = last_exc or RuntimeError("batch failed")
            # Đã thử lại đủ lượt mà vẫn hỏng. Lùi về tuần tự để không mất cả khối.
            #
            # CHỈ tắt batch vĩnh viễn khi endpoint thật sự KHÔNG TỒN TẠI (404/501).
            # Trước đây tắt cho mọi lỗi là sai: đo trên PTIT thì HTTP 500 thân rỗng
            # xuất hiện ở CẢ endpoint đơn lẫn batch, tức là server quá tải tạm thời
            # — tắt batch lúc đó biến mỗi test thành một request và làm server ngộp
            # nặng hơn, đúng thứ đã gây ra hàng loạt Submission Error.
            _code = getattr(res, "status_code", None) if res is not None else None
            if _code in (404, 501):
                _BATCH_DISABLED = True
            if not _BATCH_WARNED:
                _BATCH_WARNED = True
                # KHÔNG đặt tên `code` ở đây — nó là tham số chứa MÃ NGUỒN bài nộp;
                # ghi đè sẽ làm đường fallback gửi số hiệu HTTP đi chấm.
                http_code = _code if _code is not None else "no response"
                body = ""
                try:
                    body = (res.text or "")[:200]
                except Exception:
                    pass
                if _code in (404, 501):
                    cause = ("endpoint /submissions/batch KHÔNG tồn tại trên máy chấm "
                             "này → tắt batch cho cả lượt.")
                elif _code is not None and 400 <= _code < 500:
                    cause = (f"lỗi PAYLOAD (HTTP {_code}) — xem body ở trên; thường là "
                             f"cpu_time_limit/memory_limit vượt trần server.")
                else:
                    cause = ("máy chấm lỗi/quá tải tạm thời — đã thử lại "
                             f"{SUBMIT_RETRIES} lượt. Giảm --workers để bớt tải.")
                print(f"  [batch] POST /submissions/batch ({len(chunk)} submission) THẤT BẠI\n"
                      f"          HTTP {http_code} | {type(e).__name__}: {str(e)[:120]}\n"
                      f"          body: {body!r}\n"
                      f"  → {cause}\n"
                      f"  → khối này chấm TUẦN TỰ (1 HTTP mỗi test).",
                      file=sys.stderr, flush=True)
            results.extend(run_solution(code, language_id, s, cpu_time_limit,
                                        memory_limit_kb, compiler_options=opts)
                           for s in chunk)
            continue

        deadline = time.time() + BATCH_POLL_TIMEOUT
        rows = None
        while time.time() < deadline:
            try:
                got = requests.get(
                    f"{JUDGE0_API_RUN}/submissions/batch",
                    params={"tokens": ",".join(tokens), "base64_encoded": "true",
                            "fields": "token,stdout,stderr,compile_output,status,time,memory"},
                    headers=JUDGE0_HEADERS, timeout=timeout).json()["submissions"]
            except Exception:
                # Mạng chớp một cái KHÔNG được giết cả khối: trước đây `break` ở
                # đây biến 20 test thành System Error và 20 kết quả chấm bị loại
                # khỏi ma trận. Token vẫn còn hiệu lực, cứ chờ rồi hỏi lại tới khi
                # hết deadline.
                time.sleep(BATCH_POLL_INTERVAL)
                continue
            # status_id <= 2 nghĩa là còn In Queue / Processing
            if all((r.get("status") or {}).get("id", 3) > 2 for r in got):
                rows = got
                break
            time.sleep(BATCH_POLL_INTERVAL)

        if rows is None:
            results.extend({"stdout": "", "stderr": "batch poll timeout",
                            "status": "System Error", "ok": False,
                            "time": 0.0, "memory": 0} for _ in chunk)
            continue

        for r in rows:
            status = (r.get("status") or {}).get("description", "Unknown")
            results.append({
                "stdout": _b64d(r.get("stdout")),
                "stderr": _b64d(r.get("stderr")) or _b64d(r.get("compile_output")),
                "status": status,
                "ok": status == "Accepted",
                "time": float(r.get("time") or 0.0),
                "memory": int(r.get("memory") or 0),
            })

    return results


def run_solution(code: str, language_id: int, stdin: str,
                 cpu_time_limit: float = 5.0, memory_limit_kb: int = 65536,
                 timeout: int = 30, compiler_options: str | None = None) -> dict:
    """
    Chạy `code` với input `stdin` trên Judge0, trả về stdout (expected output).

    Trả về dict:
        {
          "stdout": str,      # output sinh ra
          "stderr": str,
          "status": str,      # vd "Accepted", "Runtime Error (NZEC)"...
          "ok": bool,         # True nếu chạy xong không lỗi (status Accepted)
          "time": float,
          "memory": int,
        }
    """
    cpu_time_limit, memory_limit_kb = _clamp_limits(cpu_time_limit, memory_limit_kb)
    payload = {
        "source_code": _b64(code),
        "language_id": language_id,
        "stdin": _b64(stdin),
        "cpu_time_limit": cpu_time_limit,
        "memory_limit": memory_limit_kb,
    }

    opts = default_compiler_options(language_id) if compiler_options is None \
        else compiler_options
    if opts:
        payload["compiler_options"] = opts

    # Thử lại khi máy chấm từ chối TẠM THỜI (429 quá tải, 5xx, đứt kết nối).
    #
    # Trước đây một cú 429 thoáng qua là bài nộp đó thành "Submission Error" và bị
    # LOẠI VĨNH VIỄN khỏi ma trận nhầm lẫn. Đo trên 1029_C: 42/50 lời giải sai và
    # 15/50 lời giải đúng chết kiểu này — số liệu benchmark thành vô nghĩa mà không
    # có gì báo động. Quá tải là chuyện thường khi chạy nhiều luồng, phải chờ rồi
    # thử lại chứ không được coi là kết quả chấm.
    res = None
    last_err = ""
    for attempt in range(SUBMIT_RETRIES):
        try:
            res = requests.post(
                f"{JUDGE0_API_RUN}/submissions?base64_encoded=true&wait=true",
                json=payload,
                headers=JUDGE0_HEADERS,
                timeout=timeout,
            )
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            res = None
        else:
            if res.status_code == 201:
                break
            # 4xx khác 429 là lỗi THẬT của request (sai language_id, payload hỏng)
            # — thử lại vô ích, trả về ngay kèm mã lỗi để còn chẩn đoán được.
            if res.status_code != 429 and not (500 <= res.status_code < 600):
                return {"stdout": "", "stderr": res.text[:500],
                        "status": f"Submission Error (HTTP {res.status_code})",
                        "ok": False, "time": 0.0, "memory": 0}
            last_err = f"HTTP {res.status_code}: {res.text[:200]}"
            res = None

        if attempt < SUBMIT_RETRIES - 1:
            time.sleep(SUBMIT_BACKOFF * (2 ** attempt) + random.uniform(0, 0.5))

    if res is None:
        return {"stdout": "", "stderr": last_err[:500],
                "status": "Submission Error (retries exhausted)",
                "ok": False, "time": 0.0, "memory": 0}

    r = res.json()
    stdout = _b64d(r.get("stdout"))
    stderr = _b64d(r.get("stderr")) or _b64d(r.get("compile_output"))
    status = r.get("status", {}).get("description", "Unknown")

    return {
        "stdout": stdout,
        "stderr": stderr,
        "status": status,
        "ok": status == "Accepted",
        "time": float(r.get("time") or 0.0),
        "memory": int(r.get("memory") or 0),
    }
