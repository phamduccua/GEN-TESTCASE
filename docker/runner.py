#!/usr/bin/env python3
"""
Runner chạy BÊN TRONG container — nhận một job JSON qua stdin, trả kết quả JSON.

Điểm khác căn bản so với Judge0: BIÊN DỊCH MỘT LẦN rồi chạy NHIỀU input. Judge0
coi mỗi (code, stdin) là một submission độc lập nên biên dịch lại mỗi test —
với 252 test cho một bài nộp C++ là 252 lần gọi g++. Ở đây là 1 lần.

Giao thức — stdin:
    {
      "language": "cpp" | "c" | "python" | "java",
      "source": "<mã nguồn>",
      "stdins": ["input1", "input2", ...],   # chạy lần lượt, cùng một binary
      "cpu_time_limit": 15.0,                # giây, cho MỖI lần chạy
      "wall_time_limit": 30.0,               # giây, chặn treo (mặc định = 2x cpu)
      "memory_limit_kb": 512000,
      "args_list": [["-n", "10"], ...],      # argv cho TỪNG lần chạy (generator testlib)
      "env": {},                             # biến môi trường (tuỳ chọn)
      "compiler_options": "-std=gnu++17 -O2",
      "digest": false,                       # true: thêm "digest" = sha256 output chuẩn hoá token
      "stdout_return_cap": null              # số: stdout dài hơn thì trả "" + "stdout_truncated"
    }

Số lần chạy = len(stdin_paths) hoặc len(stdins) hoặc len(args_list). Generator
testlib không đọc stdin mà nhận tham số dòng lệnh (`./gen -n 10 -type rand`),
nên chỉ cần `args_list`; stdin khi đó là rỗng.

stdout:
    {
      "compile_ok": true,
      "compile_output": "",
      "results": [
        {"stdout": "...", "stderr": "...", "status": "Accepted",
         "ok": true, "time": 0.01, "memory": 3200, "exit_code": 0}
      ]
    }

Nhãn `status` dùng ĐÚNG từ vựng Judge0 (Accepted / Time Limit Exceeded /
Runtime Error (NZEC) / Compilation Error) để pipeline không phải sửa chỗ nào.
"""

# Annotation kiểu `int | None` (PEP 604) chỉ chạy từ Python 3.10, mà ảnh nền là
# Ubuntu 20.04 với Python 3.8 — chọn nền cũ để khớp GCC 9 / glibc 2.31 của máy
# chấm thật. Hoãn đánh giá annotation, nếu không runner chết ngay lúc nạp module.
from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time

# stdout của một test có thể tới hàng trăm MB (generator sinh test lớn). Đọc
# thẳng vào bộ nhớ là chấp nhận được vì container được cấp RAM riêng, nhưng vẫn
# chặn trần để một generator chạy loạn không giết cả container.
STDOUT_CAP = 400_000_000
STDERR_CAP = 200_000

# Cache binary theo sha256(ngôn ngữ, cờ, mã nguồn). Pipeline gọi CÙNG một
# generator/validator testlib nhiều lần (mỗi vòng sửa, mỗi chủ đề) và g++ với
# testlib.h mất ~5 s mỗi lần — cache biến các lần sau thành tức thì.
CACHE_DIR = "/work/cache"
CACHE_MAX_ENTRIES = 256


def _spec(language: str, workdir: str, compiler_options: str) -> dict:
    """Trả về cách biên dịch + cách chạy cho từng ngôn ngữ."""
    opts = compiler_options.split() if compiler_options else []
    if language in ("cpp", "c++"):
        src = os.path.join(workdir, "main.cpp")
        exe = os.path.join(workdir, "main")
        return {
            "src": src,
            "compile": ["g++", "-x", "c++", src, "-o", exe] + (opts or ["-std=gnu++17", "-O2"]),
            "run": [exe],
            "rlimit_as": True,
        }
    if language == "c":
        src = os.path.join(workdir, "main.c")
        exe = os.path.join(workdir, "main")
        return {
            "src": src,
            "compile": ["gcc", "-x", "c", src, "-o", exe] + (opts or ["-std=gnu11", "-O2"]),
            "run": [exe],
            "rlimit_as": True,
        }
    if language == "java":
        # javac bắt buộc tên file trùng tên class public → luôn dùng Main.java.
        src = os.path.join(workdir, "Main.java")
        return {
            "src": src,
            "compile": ["javac", "-d", workdir, src],
            # RLIMIT_AS không dùng được với JVM: nó đặt trước hàng GB bộ nhớ ảo và
            # sẽ chết ngay lúc khởi động. Giới hạn bằng -Xmx thay thế.
            "run": ["java", "-XX:+UseSerialGC", "-Xss64m", "-cp", workdir, "Main"],
            "rlimit_as": False,
            "java_heap": True,
        }
    if language in ("python", "python3", "py3"):
        src = os.path.join(workdir, "main.py")
        return {
            "src": src,
            "compile": None,
            "run": ["python3", src],
            "rlimit_as": True,
        }
    if language in ("python2", "py2"):
        # Dataset có nhiều bài nộp Python 2; chạy chúng bằng python3 sẽ lỗi cú
        # pháp (`print x`, `raw_input`) và bị hiểu nhầm thành lời giải hỏng.
        src = os.path.join(workdir, "main.py")
        return {
            "src": src,
            "compile": None,
            "run": ["python2", src],
            "rlimit_as": True,
        }
    raise ValueError(f"ngôn ngữ không hỗ trợ: {language}")


def _preexec(cpu_seconds: int, mem_bytes: int | None):
    """
    Đặt giới hạn tài nguyên cho tiến trình con NGAY TRƯỚC khi exec.

    RLIMIT_CPU là hàng rào cứng của kernel: hết giờ CPU thì tiến trình bị SIGKILL
    dù có bận rộn thế nào. Nó chặn được vòng lặp vô hạn mà timeout ở tầng Python
    (đo đồng hồ tường) không chặn nổi khi máy đang tải nặng.
    """
    def _fn():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        if mem_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        # Stack như Codeforces (không giới hạn riêng — chỉ bị chặn bởi memory limit qua
        # RLIMIT_AS). Mặc định 8 MB của container làm lời giải ĐÚNG đệ quy sâu bị
        # SIGSEGV trên test lớn suy biến (1000_E: 59/145 S+ trượt, đa số SIGSEGV).
        try:
            resource.setrlimit(resource.RLIMIT_STACK,
                               (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass
        # Không cho tiến trình con đẻ tiến trình mới (fork bomb) và không cho ghi
        # file khổng lồ. 256 tiến trình đủ cho JVM, 1GB đủ cho mọi test hợp lệ.
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 30, 1 << 30))
        except (ValueError, OSError):
            pass
        os.setsid()
    return _fn


def _run_one(spec: dict, stdin_data: str | None, cpu_limit: float, wall_limit: float,
             mem_kb: int, env: dict, stdin_path: str | None = None,
             args: list | None = None, digest: bool = False,
             stdout_return_cap: int | None = None) -> dict:
    """
    Chạy một lần. `stdin_path` khác None thì ĐỌC THẲNG TỪ FILE.

    Đây là điểm sống còn về hiệu năng: test của một bài có thể tới 1 GB. Nếu
    truyền nội dung qua JSON thì mỗi bài nộp phải serialize + bơm lại toàn bộ
    chỗ đó (đo được: 2.3s json.dumps + 500 MB qua pipe cho MỖI bài nộp, 50 bài là
    25 GB). Mở file rồi giao thẳng cho tiến trình con thì kernel lo phần đọc,
    không byte nào đi qua Python.
    """
    mem_bytes = mem_kb * 1024 if spec.get("rlimit_as") else None
    cmd = list(spec["run"])
    if spec.get("java_heap"):
        cmd.insert(1, f"-Xmx{max(64, mem_kb // 1024)}m")
    cmd += [str(a) for a in (args or [])]

    run_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "LANG": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        **{str(k): str(v) for k, v in (env or {}).items()},
    }

    t0 = time.time()
    fin = None
    tmp_in = None
    try:
        # stdin PHẢI là file thật, không bao giờ là pipe.
        #
        # Rất nhiều bài nộp dùng thủ thuật đọc nhanh
        #     sys.stdin = BytesIO(os.read(0, os.fstat(0).st_size))
        # Với pipe thì fstat trả st_size = 0 nên chúng đọc được 0 byte và chết,
        # dù lời giải hoàn toàn đúng. Máy chấm thật (Codeforces, Judge0) đều đổ
        # stdin từ file nên các bài đó chạy bình thường; dùng pipe ở đây sẽ tạo ra
        # Runtime Error giả và biến lời giải đúng thành FP.
        if stdin_path:
            fin = open(stdin_path, "rb")
        else:
            tmp_in = tempfile.NamedTemporaryFile(prefix="stdin_", dir="/work",
                                                 delete=False)
            tmp_in.write((stdin_data or "").encode("utf-8", "replace"))
            tmp_in.flush()
            tmp_in.close()
            fin = open(tmp_in.name, "rb")

        proc = subprocess.Popen(
            cmd,
            stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=run_env, cwd="/work",
            preexec_fn=_preexec(int(cpu_limit) + 1, mem_bytes),
        )
    except Exception as e:
        if fin:
            fin.close()
        if tmp_in:
            try:
                os.unlink(tmp_in.name)
            except OSError:
                pass
        return {"stdout": "", "stderr": f"spawn failed: {e}", "status": "Internal Error",
                "ok": False, "time": 0.0, "memory": 0, "exit_code": -1}

    try:
        out, err = proc.communicate(timeout=wall_limit)
        timed_out = False
    except subprocess.TimeoutExpired:
        # Giết cả nhóm tiến trình (đã setsid) chứ không chỉ tiến trình cha.
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except Exception:
            pass
        out, err = proc.communicate()
        timed_out = True
    finally:
        if fin:
            fin.close()
        if tmp_in:
            try:
                os.unlink(tmp_in.name)
            except OSError:
                pass

    elapsed = time.time() - t0
    rc = proc.returncode

    # ru_maxrss của TOÀN BỘ tiến trình con tính từ đầu — cộng dồn, nên chỉ là ước
    # lượng trần trên cho lần chạy này. Đủ dùng để phát hiện test ăn bộ nhớ.
    try:
        mem_used = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    except Exception:
        mem_used = 0

    if timed_out or rc == -24:                      # SIGXCPU = hết RLIMIT_CPU
        status = "Time Limit Exceeded"
    elif rc == -9 and elapsed >= wall_limit * 0.9:
        status = "Time Limit Exceeded"
    elif rc == 0:
        status = "Accepted"
    elif rc == -11:                                 # SIGSEGV — thường là tràn bộ nhớ/stack
        status = "Runtime Error (SIGSEGV)"
    else:
        status = "Runtime Error (NZEC)"

    result = {
        "stdout": out.decode("utf-8", "replace")[:STDOUT_CAP],
        "stderr": err.decode("utf-8", "replace")[:STDERR_CAP],
        "status": status,
        "ok": status == "Accepted",
        "time": round(elapsed, 4),
        "memory": int(mem_used),
        "exit_code": rc,
    }
    if digest:
        # Băm output đã chuẩn hoá theo TOKEN (ngữ nghĩa so khớp của host), để đánh
        # giá đồng thuận so được output cỡ trăm MB mà không kéo chúng qua JSON.
        result["digest"] = hashlib.sha256(b" ".join(out.split())).hexdigest()[:32]
    if stdout_return_cap is not None and len(result["stdout"]) > stdout_return_cap:
        result["stdout"] = ""
        result["stdout_truncated"] = True
    if stdout_return_cap is not None:
        result["stderr"] = result["stderr"][:500]     # chỉ để chẩn đoán, đừng phình JSON
    return result


def _prepare_binary(language: str, source: str, copts: str) -> tuple[dict, str | None]:
    """
    Biên dịch (hoặc lấy từ cache) và trả (spec, lỗi biên dịch | None).

    Biên dịch vào thư mục tạm rồi rename nguyên tử, nên hai lời gọi song song
    cùng biên dịch một mã không giẫm lên nhau.
    """
    key = hashlib.sha256(f"{language}|{copts}|{source}".encode("utf-8", "replace")).hexdigest()[:32]
    target = os.path.join(CACHE_DIR, key)
    spec = _spec(language, target, copts)
    if os.path.exists(os.path.join(target, ".ok")):
        os.utime(target)
        return spec, None

    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="build_", dir=CACHE_DIR)
    tmp_spec = _spec(language, tmp, copts)
    with open(tmp_spec["src"], "w", encoding="utf-8") as f:
        f.write(source)
    if tmp_spec["compile"]:
        try:
            cp = subprocess.run(tmp_spec["compile"], capture_output=True, text=True,
                                timeout=120, cwd=tmp)
        except subprocess.TimeoutExpired:
            shutil.rmtree(tmp, ignore_errors=True)
            return spec, "biên dịch quá thời gian"
        if cp.returncode != 0:
            shutil.rmtree(tmp, ignore_errors=True)
            return spec, (cp.stderr or cp.stdout)[:4000]
    open(os.path.join(tmp, ".ok"), "w").close()
    try:
        os.rename(tmp, target)
    except OSError:                         # lời gọi khác vừa biên dịch xong cùng mã
        shutil.rmtree(tmp, ignore_errors=True)
    _evict_cache()
    return spec, None


def _evict_cache() -> None:
    """Giữ tối đa CACHE_MAX_ENTRIES; chỉ xoá mục không dùng trong 1 giờ (tránh xoá binary đang chạy)."""
    try:
        entries = [os.path.join(CACHE_DIR, e) for e in os.listdir(CACHE_DIR)
                   if not e.startswith("build_")]
    except OSError:
        return
    if len(entries) <= CACHE_MAX_ENTRIES:
        return
    entries.sort(key=os.path.getmtime)
    cutoff = time.time() - 3600
    for path in entries[: len(entries) - CACHE_MAX_ENTRIES]:
        if os.path.getmtime(path) < cutoff:
            shutil.rmtree(path, ignore_errors=True)


def main() -> None:
    job = json.loads(sys.stdin.read())
    language = str(job.get("language", "python"))
    source = job.get("source", "")
    # `stdin_paths` (đường dẫn trong container, qua volume mount) được ưu tiên hơn
    # `stdins` (nội dung nhúng trong JSON). Xem chú thích ở _run_one về lý do.
    stdin_paths = job.get("stdin_paths") or []
    args_list = job.get("args_list") or []
    n = len(stdin_paths) or len(job.get("stdins") or []) or len(args_list) or 1
    stdins = job.get("stdins") or [""] * n
    cpu_limit = float(job.get("cpu_time_limit", 15.0))
    wall_limit = float(job.get("wall_time_limit") or max(5.0, cpu_limit * 2))
    mem_kb = int(job.get("memory_limit_kb", 512_000))
    env = job.get("env") or {}
    copts = job.get("compiler_options") or ""
    digest = bool(job.get("digest"))
    cap = job.get("stdout_return_cap")
    stdout_return_cap = int(cap) if cap is not None else None

    def _fail_all(status: str, msg: str) -> dict:
        return {"compile_ok": False, "compile_output": msg,
                "results": [{"stdout": "", "stderr": msg, "status": status, "ok": False,
                             "time": 0.0, "memory": 0, "exit_code": -1} for _ in range(n)]}

    try:
        # ---- Biên dịch MỘT lần (hoặc lấy từ cache) ----
        try:
            spec, compile_error = _prepare_binary(language, source, copts)
        except ValueError as e:
            print(json.dumps(_fail_all("Internal Error", str(e))))
            return
        if compile_error is not None:
            print(json.dumps(_fail_all("Compilation Error", compile_error)))
            return

        # ---- Chạy N lần trên cùng một binary ----
        #
        # DỪNG SỚM ngay trong container. Bài nộp sai thường rớt ở test đầu; chạy
        # nốt 125 test còn lại chỉ để biết nó vẫn sai là phí một nửa khối lượng
        # chấm. Host không thể dừng giữa chừng vì cả loạt đi trong MỘT lời gọi —
        # nên phép so sánh phải nằm ở đây.
        expected = job.get("expected") or []
        expected_paths = job.get("expected_paths") or []
        have_expected = len(expected) == n or len(expected_paths) == n
        stop_on_fail = bool(job.get("stop_on_fail")) and have_expected

        def _expected_at(i: int) -> str:
            # Đáp án mong đợi cũng đọc từ file khi có đường dẫn — cùng lý do như
            # đầu vào: không kéo hàng trăm MB qua JSON.
            if expected_paths:
                try:
                    with open(expected_paths[i], "r", encoding="utf-8",
                              errors="replace") as f:
                        return f.read()
                except OSError:
                    return ""
            return str(expected[i]) if i < len(expected) else ""

        results = []
        for i in range(n):
            r = _run_one(spec, None if stdin_paths else (stdins[i] if i < len(stdins) else ""),
                         cpu_limit, wall_limit, mem_kb, env,
                         stdin_path=stdin_paths[i] if stdin_paths else None,
                         args=args_list[i] if i < len(args_list) else None,
                         digest=digest, stdout_return_cap=stdout_return_cap)
            results.append(r)
            if not stop_on_fail:
                continue
            if not r["ok"]:
                break                       # TLE / RE — khỏi chạy tiếp
            # So khớp theo TOKEN: tách theo khoảng trắng, bỏ qua khác biệt về
            # dấu cách và xuống dòng. Trùng đúng quy ước "token" của host.
            if r["stdout"].split() != _expected_at(i).split():
                r["status"] = "Wrong Answer"
                r["ok"] = False
                break

        print(json.dumps({"compile_ok": True, "compile_output": "",
                          "results": results, "stopped_early": len(results) < n}))
    except Exception as e:
        out = _fail_all("Internal Error", f"{type(e).__name__}: {e}")
        print(json.dumps(out))


if __name__ == "__main__":
    main()
