"""
Máy chấm CỤC BỘ chạy trong Docker — máy chấm DUY NHẤT của pipeline.

API: `run_solution`, `run_batch` (bài nộp/oracle), `run_program_batch`
(generator/validator testlib, có `args_list`), `LANG`.

Vì sao bỏ Judge0 PTIT:
  * trả HTTP 500 thân rỗng khi quá tải — hỏng hàng loạt bài nộp thành
    Submission Error và ma trận nhầm lẫn mất nghĩa;
  * chặn cứng cpu_time_limit <= 15s, memory <= 512000 KB;
  * mỗi test là một vòng khứ hồi HTTP, và mỗi test biên dịch lại từ đầu.
Container cục bộ bỏ cả ba: không mạng, giới hạn do ta đặt, và BIÊN DỊCH MỘT LẦN
cho cả loạt test.

Chuẩn bị (chạy MỘT lần). Phải mount các thư mục test (xem MOUNTS) để container
đọc test thẳng từ đĩa:
    docker build -t tcgen-judge ./docker
    docker run -d --name tcgen-judge --network none --memory 4g \
        -v "$PWD/bench_out:/data:ro" \
        -v "$PWD/bench_out_dataset:/data_dataset:ro" \
        -v "$PWD/bench_hardtestgen:/data_hardtest:ro" \
        -v "$PWD/bench_codecontest_o:/data_cco:ro" \
        tcgen-judge
    # (Windows Git Bash: thêm MSYS_NO_PATHCONV=1 phía trước để khỏi bẻ /data)

Kiểm tra:
    python local_judge.py --selftest

Pipeline luôn dùng module này (pipelines/execution.py) — không còn máy chấm qua API.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

CONTAINER = os.getenv("TCGEN_JUDGE_CONTAINER", "tcgen-judge")
RUNNER = "/opt/runner/runner.py"

# Thư mục test được MOUNT vào container, và ta chỉ gửi ĐƯỜNG DẪN thay vì nội dung.
#
# Vì sao bắt buộc: test của một bài có thể tới 1 GB (đo trên 1029_C: 1054 MB /
# 252 file). Nhúng nội dung vào JSON nghĩa là mỗi bài nộp phải serialize lại toàn
# bộ chỗ đó — 2.3s json.dumps + ~500 MB qua pipe MỖI bài nộp, 50 bài là 25 GB và
# hơn một giờ đồng hồ chỉ để chuyển đi chuyển lại cùng một dữ liệu. Với mount thì
# dữ liệu nằm yên một chỗ, kernel đọc thẳng vào tiến trình con.
_ROOT = os.path.dirname(os.path.abspath(__file__))

# Chỉ mount eval/ (mọi bộ test: ours, baseline, test mẫu — xem docs/evaluation.md).
# Không mount cả repo để tránh phơi mã nguồn cho code submission. Thêm thư mục
# khác qua env TCGEN_EXTRA_MOUNT="host:container".
MOUNTS: list[tuple[str, str]] = [
    (os.path.join(_ROOT, "eval"), "/data_eval"),
]
if _extra := os.getenv("TCGEN_EXTRA_MOUNT"):
    _h, _, _c = _extra.rpartition(":")
    if _h and _c:
        MOUNTS.append((os.path.abspath(_h), _c))


def mount_flags() -> list[str]:
    """Cờ `-v host:container:ro` cho `docker run`. Tạo thư mục host nếu chưa có."""
    flags = []
    for host, cont in MOUNTS:
        os.makedirs(host, exist_ok=True)
        flags += ["-v", f"{host}:{cont}:ro"]
    return flags


def to_container_path(host_path: str) -> str | None:
    """
    Đường dẫn trên host → đường dẫn trong container, thử LẦN LƯỢT từng mount.

    Trả None nếu file nằm ngoài MỌI thư mục được mount — lúc đó bên gọi phải quay
    về nhúng nội dung, vì container không nhìn thấy file đó.
    """
    ap = os.path.abspath(host_path)
    for host, cont in MOUNTS:
        try:
            rel = os.path.relpath(ap, host)
        except ValueError:                  # khác ổ đĩa trên Windows
            continue
        if not rel.startswith(".."):
            return cont + "/" + rel.replace("\\", "/")
    return None

# Giữ đúng language_id của Judge0 để phần còn lại của pipeline không phải đổi gì.
LANG = {
    "python": 71,
    "cpp": 54,
    "c": 50,
    "java": 62,
}

_CPP_IDS = {52, 53, 54, 76}
_C_IDS = {48, 49, 50, 75}
# 70 = Python 2.7, 71 = Python 3 theo đúng bảng của Judge0. PHẢI tách hai id này:
# gộp chúng lại rồi chạy tất cả bằng python3 khiến mọi bài nộp Python 2 lỗi cú
# pháp và bị loại oan khỏi ma trận nhầm lẫn (đo trên 1029_C: mất 12/50 lời giải đúng).
_PY2_IDS = {70}
_PY3_IDS = {71}
_JAVA_IDS = {62, 63, 91}

DEFAULT_COMPILER_OPTIONS = {
    **{i: "-std=gnu++17 -O2" for i in _CPP_IDS},
    **{i: "-std=gnu11 -O2" for i in _C_IDS},
}

# Không còn trần của máy chấm ngoài, nhưng vẫn giữ hai hằng số này để lời gọi cũ
# không vỡ. Đặt rộng rãi vì container là của ta.
MAX_CPU_TIME_LIMIT = float(os.getenv("JUDGE_MAX_CPU_TIME", "60"))
MAX_MEMORY_LIMIT_KB = int(os.getenv("JUDGE_MAX_MEMORY_KB", "2048000"))
BATCH_MAX = int(os.getenv("JUDGE_BATCH_MAX", "1000"))   # 1 lần exec chạy cả loạt


def default_compiler_options(language_id: int) -> str:
    return DEFAULT_COMPILER_OPTIONS.get(language_id, "")


def _lang_name(language_id: int) -> str:
    if language_id in _CPP_IDS:
        return "cpp"
    if language_id in _C_IDS:
        return "c"
    if language_id in _JAVA_IDS:
        return "java"
    if language_id in _PY2_IDS:
        return "python2"
    if language_id in _PY3_IDS:
        return "python"
    return "python"


def container_ready() -> tuple[bool, str]:
    """(container đang chạy?, thông điệp chẩn đoán)."""
    try:
        p = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                           capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return False, "không tìm thấy lệnh `docker` — Docker chưa cài hoặc chưa vào PATH"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    if p.returncode != 0:
        return False, (f"container {CONTAINER!r} chưa tồn tại. Tạo bằng:\n"
                       f"  docker build -t tcgen-judge ./docker\n"
                       f"  docker run -d --name {CONTAINER} --network none --memory 4g tcgen-judge")
    if p.stdout.strip() != "true":
        return False, f"container {CONTAINER!r} đang dừng — chạy: docker start {CONTAINER}"
    return True, "ok"


def _exec_job(job: dict, timeout: int) -> dict:
    """Gửi job JSON vào container qua `docker exec`, nhận JSON kết quả."""
    try:
        p = subprocess.run(
            ["docker", "exec", "-i", CONTAINER, "python3", RUNNER],
            input=json.dumps(job), capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return {"_error": f"docker exec quá {timeout}s"}
    except FileNotFoundError:
        return {"_error": "không tìm thấy lệnh `docker`"}
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {e}"}

    if not p.stdout.strip():
        return {"_error": f"runner không trả gì (rc={p.returncode}): {p.stderr[:300]}"}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError as e:
        return {"_error": f"kết quả không phải JSON ({e}): {p.stdout[:300]}"}


def _err_results(msg: str, n: int) -> list[dict]:
    return [{"stdout": "", "stderr": msg, "status": "System Error",
             "ok": False, "time": 0.0, "memory": 0} for _ in range(n)]


def run_batch(code: str, language_id: int, stdins: list[str],
              cpu_time_limit: float = 15.0, memory_limit_kb: int = 512_000,
              compiler_options: str | None = None,
              timeout: int = 600,
              stdin_paths: list[str] | None = None,
              expected_paths: list[str] | None = None,
              stop_on_fail: bool = False,
              digest: bool = False,
              stdout_return_cap: int | None = None) -> list[dict]:
    """
    Chấm MỘT bài nộp trên NHIỀU đầu vào — biên dịch một lần, chạy cả loạt.

    Khác Judge0 ở chỗ quyết định: cả loạt đi trong MỘT lời gọi `docker exec` và
    dùng CHUNG một binary. Với bài nộp C++ chạy 252 test, Judge0 phải biên dịch
    252 lần và tốn 252 vòng HTTP; ở đây là 1 lần biên dịch, 1 lần exec.

    `stdin_paths` (đường dẫn HOST tới file input) — dùng khi có, để KHÔNG phải
    nhét hàng trăm MB test vào JSON cho mỗi bài nộp. Kèm `expected_paths` +
    `stop_on_fail=True` thì runner tự so đáp án và DỪNG ở test sai đầu tiên, nên
    lời giải sai không phải chạy hết cả loạt.

    `digest=True` thêm "digest" (sha256 của output chuẩn hoá token) vào mỗi kết
    quả; kèm `stdout_return_cap` thì stdout dài hơn ngưỡng không được gửi về. Đánh
    giá đồng thuận cần output của MỌI lần chạy, nên phải so bằng digest.
    """
    n = len(stdin_paths) if stdin_paths else len(stdins)
    if not n:
        return []

    opts = default_compiler_options(language_id) if compiler_options is None \
        else compiler_options
    job = {
        "language": _lang_name(language_id),
        "source": code,
        "cpu_time_limit": min(float(cpu_time_limit), MAX_CPU_TIME_LIMIT),
        "memory_limit_kb": min(int(memory_limit_kb), MAX_MEMORY_LIMIT_KB),
        "compiler_options": opts,
        "digest": digest,
        "stdout_return_cap": stdout_return_cap,
    }

    # Đổi sang đường dẫn container; chỉ cần MỘT file nằm ngoài vùng mount là phải
    # quay hết về cách nhúng nội dung, vì trộn hai kiểu sẽ lệch chỉ số kết quả.
    cpaths = [to_container_path(p) for p in stdin_paths] if stdin_paths else None
    if cpaths and all(p is not None for p in cpaths):
        job["stdin_paths"] = cpaths
        if expected_paths and stop_on_fail:
            epaths = [to_container_path(p) for p in expected_paths]
            if all(p is not None for p in epaths):
                job["expected_paths"] = epaths
                job["stop_on_fail"] = True
    else:
        job["stdins"] = list(stdins)

    resp = _exec_job(job, timeout)
    if "_error" in resp:
        return _err_results(resp["_error"], n)

    results = resp.get("results") or []
    # Runner DỪNG SỚM thì trả ít kết quả hơn — đó là hành vi mong muốn, không
    # phải lỗi; bên gọi nhìn số lượng để biết đã dừng ở test nào.
    if resp.get("stopped_early"):
        return results
    if len(results) != n:
        results += _err_results("runner trả thiếu kết quả", n - len(results))
    return results[:n]


def run_solution(code: str, language_id: int, stdin: str,
                 cpu_time_limit: float = 15.0, memory_limit_kb: int = 512_000,
                 timeout: int = 300, compiler_options: str | None = None) -> dict:
    """Chạy một bài nộp trên MỘT đầu vào (bọc run_batch cho tương thích API cũ)."""
    out = run_batch(code, language_id, [stdin], cpu_time_limit, memory_limit_kb,
                    compiler_options, timeout)
    return out[0] if out else _err_results("không có kết quả", 1)[0]


def run_program_batch(code: str, language: str = "cpp",
                      stdins: list[str] | None = None,
                      args_list: list[list[str]] | None = None,
                      env: dict | None = None, cpu_time_limit: float = 30.0,
                      memory_limit_kb: int = 1_024_000, timeout: int = 900) -> dict:
    """
    Chạy generator hoặc validator testlib trong container — BIÊN DỊCH MỘT LẦN,
    chạy N lần.

    Khác `run_solution` ở những điểm generator/validator cần:
      * `args_list` — tham số dòng lệnh cho TỪNG lần chạy. Generator testlib được
        điều khiển bằng lệnh kiểu `./gen -type max -n 100000`, và testlib băm
        toàn bộ argv làm seed nên cùng lệnh luôn ra cùng test;
      * testlib.h có sẵn trong ảnh (không có trên máy chấm ngoài);
      * giới hạn rộng hơn, vì generator dựng cấu trúc lớn và output có thể hàng
        trăm MB — thứ mà máy chấm ngoài không cho qua.

    Số lần chạy = len(stdins) hoặc len(args_list). Trả
    {"compile_ok", "compile_output", "results": [...]} (results cùng thứ tự).
    """
    n = len(stdins or []) or len(args_list or []) or 1
    job = {
        "language": language,
        "source": code,
        "cpu_time_limit": min(float(cpu_time_limit), MAX_CPU_TIME_LIMIT),
        "memory_limit_kb": min(int(memory_limit_kb), MAX_MEMORY_LIMIT_KB),
        "env": env or {},
    }
    if stdins:
        job["stdins"] = list(stdins)
    if args_list:
        job["args_list"] = [[str(a) for a in args] for args in args_list]
    resp = _exec_job(job, timeout)
    if "_error" in resp:
        return {"compile_ok": False, "compile_output": resp["_error"],
                "results": _err_results(resp["_error"], n)}
    results = resp.get("results") or []
    if len(results) < n:
        results += _err_results("runner trả thiếu kết quả", n - len(results))
    return {"compile_ok": bool(resp.get("compile_ok")),
            "compile_output": resp.get("compile_output", ""),
            "results": results[:n]}


def run_program(code: str, language: str = "python", stdin: str = "",
                env: dict | None = None, cpu_time_limit: float = 30.0,
                memory_limit_kb: int = 1_024_000, timeout: int = 300,
                args: list[str] | None = None) -> dict:
    """Chạy generator hoặc validator MỘT lần (bọc run_program_batch)."""
    res = run_program_batch(code, language, stdins=[stdin],
                            args_list=[args] if args else None, env=env,
                            cpu_time_limit=cpu_time_limit,
                            memory_limit_kb=memory_limit_kb, timeout=timeout)
    return res["results"][0]


# --------------------------------------------------------------------------- #
# Tự kiểm
# --------------------------------------------------------------------------- #

def _selftest() -> int:
    ok, msg = container_ready()
    print(f"container {CONTAINER!r}: {msg}")
    if not ok:
        return 1

    fails = 0

    def check(name, cond, detail=""):
        nonlocal fails
        print(f"  [{'OK ' if cond else 'FAIL'}] {name}{'' if cond else '  ' + detail}")
        if not cond:
            fails += 1

    r = run_batch("print(sum(map(int, input().split())))", LANG["python"],
                  ["1 2", "10 20", "3 4"])
    check("python, 3 input, 1 lần biên dịch",
          [x["stdout"].strip() for x in r] == ["3", "30", "7"], str(r))

    cpp = ('#include <bits/stdc++.h>\nint main(){long long a,b;std::cin>>a>>b;'
           'std::cout<<a*b<<"\\n";}')
    r = run_batch(cpp, LANG["cpp"], ["3 4", "100000 100000"])
    check("cpp C++17 + -O2",
          [x["stdout"].strip() for x in r] == ["12", "10000000000"], str(r))

    # Dataset có ~1/4 bài nộp là Python 2; chạy nhầm bằng python3 thì `print x`
    # lỗi cú pháp và bài nộp bị loại oan. Cú pháp dưới đây CHỈ chạy trên Python 2.
    r = run_batch("print 'py2', int(raw_input())", 70, ["41"])
    check("python2 (id 70) chạy đúng cú pháp cũ",
          r[0]["stdout"].strip() == "py2 41",
          f"{r[0]['status']}: {r[0]['stderr'][:120]}")

    # Thủ thuật đọc nhanh rất phổ biến trong bài nộp thi đấu: nó lấy kích thước
    # stdin bằng fstat, nên CHỈ chạy khi stdin là file thật. Cấp pipe thì st_size
    # = 0 → đọc rỗng → Runtime Error giả trên một lời giải đúng.
    fastio = ("import os, sys\n"
              "from io import BytesIO\n"
              "sys.stdin = BytesIO(os.read(0, os.fstat(0).st_size))\n"
              "print(sum(map(int, sys.stdin.read().split())))")
    r = run_batch(fastio, LANG["python"], ["1 2 3 4"])
    check("stdin là FILE (thủ thuật fstat đọc nhanh)",
          r[0]["stdout"].strip() == "10",
          f"{r[0]['status']}: {r[0]['stderr'][:120]}")

    java = ('public class Main{public static void main(String[] a){'
            'java.util.Scanner s=new java.util.Scanner(System.in);'
            'System.out.println(s.nextInt()+s.nextInt());}}')
    r = run_batch(java, LANG["java"], ["5 6"])
    check("java (Main.java)", r[0]["stdout"].strip() == "11", str(r))

    r = run_batch("while True: pass", LANG["python"], [""], cpu_time_limit=2.0)
    check("bắt được vòng lặp vô hạn → TLE",
          r[0]["status"] == "Time Limit Exceeded", str(r[0]["status"]))

    r = run_batch("import sys; sys.exit(3)", LANG["python"], [""])
    check("bắt được exit khác 0 → RE", "Runtime Error" in r[0]["status"], str(r[0]["status"]))

    r = run_batch("int main(){ syntax error", LANG["cpp"], [""])
    check("bắt được lỗi biên dịch", r[0]["status"] == "Compilation Error", str(r[0]["status"]))

    g = "import os\nprint(os.environ.get('X', '?'))"
    r = run_program(g, "python", env={"X": "7"})
    check("chương trình nhận biến môi trường", r["stdout"].strip() == "7", repr(r["stdout"]))

    # registerGen cần argc/argv nên main PHẢI khai báo chúng — viết `int main()`
    # thì lỗi là "argc was not declared", chẳng liên quan gì tới testlib.
    cc = ('#include "testlib.h"\n'
          'int main(int argc, char* argv[]){\n'
          '    registerGen(argc, argv, 1);\n'
          '    printf("%d\\n", rnd.next(1, 100));\n'
          '    return 0;\n'
          '}')
    r = run_batch(cc, LANG["cpp"], [""])
    check("testlib.h có sẵn và sinh được số ngẫu nhiên",
          r[0]["status"] == "Accepted" and r[0]["stdout"].strip().isdigit(),
          f"{r[0]['status']}: {r[0]['stderr'][:150]}")

    # Generator theo CHỦ ĐỀ: một chương trình, rẽ nhánh theo `-type`, nhận tham số
    # qua cmd. Cùng lệnh → cùng test; nhãn seed `r1` chèn sau tên chương trình
    # đổi seed mà testlib không coi là option.
    gen = ('#include "testlib.h"\n'
           'int main(int argc, char* argv[]){\n'
           '    registerGen(argc, argv, 1);\n'
           '    std::string t = opt<std::string>("type"); int n = opt<int>("n");\n'
           '    if (t == "small") printf("%d %d\\n", n, rnd.next(1, 1000000));\n'
           '    else if (t == "big") printf("%d %d\\n", n * 1000, rnd.next(1, 1000000));\n'
           '    else quitf(_fail, "unknown type");\n'
           '}')
    res = run_program_batch(gen, "cpp", args_list=[
        ["-type", "small", "-n", "3"], ["-type", "small", "-n", "3"],
        ["r1", "-type", "small", "-n", "3"], ["-type", "big", "-n", "3"]])
    outs = [x["stdout"] for x in res["results"]]
    check("generator testlib nhận args_list, cùng lệnh cùng test, nhãn seed đổi test",
          res["compile_ok"] and all(x["ok"] for x in res["results"])
          and outs[0] == outs[1] and outs[0] != outs[2] and outs[3].startswith("3000 "),
          f"{res['compile_output'][:150]} {outs}")

    val = ('#include "testlib.h"\n'
           'int main(int argc, char* argv[]){\n'
           '    registerValidation(argc, argv);\n'
           '    inf.readInt(1, 10, "n"); inf.readEoln(); inf.readEof();\n'
           '}')
    res = run_program_batch(val, "cpp", stdins=["5\n", "11\n", "5 \n"])
    check("validator testlib chấp nhận/từ chối đúng",
          [x["ok"] for x in res["results"]] == [True, False, False],
          str([(x["status"], x["stderr"][:60]) for x in res["results"]]))

    print(f"\n{'TẤT CẢ ĐẠT' if not fails else str(fails) + ' MỤC HỎNG'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    ok, msg = container_ready()
    print(msg)
    print("\nChạy `python local_judge.py --selftest` để kiểm toàn bộ.")
