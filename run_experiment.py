"""
Bộ điều phối thực nghiệm — chạy TIẾP từ chỗ đã dừng, mọi bước đều có resume.

Thường được gọi qua CHAY.bat (tự bật Docker, chat2api, tcgen-judge rồi chạy file
này ở nền) và dừng bằng DUNG.bat. Có thể gọi thẳng:

    python run_experiment.py            # chạy tiếp
    python run_experiment.py --status   # xem tiến độ

Các bước (cấu hình ở eval/experiment.json, tạo mặc định ở lần đầu):
  1. select_problems.py   nếu chưa có danh sách bài
  2. build_pools.py       oracle + pool S+/S− (bài đã có pool được bỏ qua)
  3. prepare_suites.py    test mẫu của đề
  4. song song:
       fetch_baselines.py  mỗi nguồn baseline một tiến trình (mạng)
       run_benchmark.py    sinh test ours (+ ablation), chia đều cho gen_workers tiến trình
  5. run_consensus_eval.py chấm + báo cáo (eval/report.md)

Mỗi tiến trình con ghi log riêng vào eval/logs/. Dừng giữa chừng không mất gì
ngoài phần đang làm dở của bài hiện tại.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
EVAL = ROOT / "eval"
LOGS = EVAL / "logs"
CONFIG = EVAL / "experiment.json"
PID_FILE = EVAL / "run.pid"

DEFAULT_CONFIG = {
    "n_problems": 1000,
    "problems_file": "eval/problems.json",
    "gen_workers": 2,          # mỗi tiến trình sinh có lúc giữ test cỡ trăm MB — 16 GB RAM chỉ đủ 2
    "eval_workers": 6,
    # Số input mỗi họ test (k). Family scale "small" vẫn sinh nhiều tệp nhỏ.
    # Dùng cho CẢ pha sinh lẫn pha chấm (bài sinh trước với k lớn hơn bị cắt lúc chấm).
    "files_per_family": 1,
    # Bản CC+ mạnh nhất + HardTests. Thêm "ccplus_1x" nếu muốn (46 GB).
    "baselines": ["ccplus_5x", "hardtests", "codecontests_o"],
    # Ablation: mỗi mục sinh một bộ test riêng vào eval/<name> với cờ thêm cho
    # run_benchmark. Tên PHẢI bắt đầu bằng "ours_" để không bao giờ dùng lọc S+ cho ours.
    "ablations": [{"name": "ours_notax", "args": ["--no-taxonomy"]}],
    # Pha chạy ở lượt này, LẦN LƯỢT, không bao giờ chồng nhau (RAM 16 GB):
    # "generate" sinh test → "fetch" tải baseline → "eval" chấm. Chạy từng pha
    # một để máy chỉ gánh một loại việc; đổi danh sách rồi CHAY.bat lại.
    "phases": ["generate"],
}

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_config() -> dict:
    EVAL.mkdir(exist_ok=True)
    if not CONFIG.exists():
        CONFIG.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg = {**DEFAULT_CONFIG, **json.loads(CONFIG.read_text(encoding="utf-8"))}
    for a in cfg["ablations"]:
        if not a["name"].startswith("ours_"):
            sys.exit(f"ablation {a['name']!r}: tên phải bắt đầu bằng 'ours_'")
    return cfg


def py(script: str, *args: str, log_name: str) -> subprocess.Popen:
    """Chạy một script Python con, stdout+stderr vào eval/logs/<log_name>.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    fh = open(LOGS / f"{log_name}.log", "a", encoding="utf-8")
    fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {script} {' '.join(args)}\n")
    fh.flush()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen([sys.executable, str(ROOT / script), *args], cwd=ROOT,
                            stdout=fh, stderr=subprocess.STDOUT, env=env)


def run_step(script: str, *args: str, log_name: str) -> None:
    rc = py(script, *args, log_name=log_name).wait()
    if rc != 0:
        raise RuntimeError(f"{script} thoát với mã {rc} — xem eval/logs/{log_name}.log")


def preflight(cfg: dict) -> None:
    sys.path.insert(0, str(ROOT))
    from local_judge import container_ready, to_container_path
    ok, msg = container_ready()
    if not ok:
        sys.exit(f"Máy chấm chưa sẵn sàng: {msg}")
    if to_container_path(str(EVAL / "x")) is None:
        sys.exit("eval/ không nằm trong MOUNTS của local_judge.py")
    if "generate" not in cfg["phases"]:
        return
    from pipelines.llm import chat_text
    try:
        chat_text("Reply with OK.", temperature=0.0)
    except Exception as e:
        sys.exit(f"LLM không trả lời được: {type(e).__name__}: {str(e)[:200]}")


def manifest_ids() -> list[str]:
    return [p["id"] for p in json.loads((EVAL / "manifest.json").read_text(encoding="utf-8"))["problems"]]


def pending_generation(out_dir: Path, ids: list[str]) -> list[str]:
    return [i for i in ids if not (out_dir / i / "_generation.json").exists()]


def purge_memory_casualties() -> list[str]:
    """
    Bản cũ của main.py NUỐT MemoryError rồi bỏ qua cả chủ đề → bài vẫn được đánh dấu
    "đã sinh" với bộ test thiếu. Rà log sinh: bài nào có chủ đề bị bỏ vì MemoryError
    thì xoá thư mục để sinh lại. Chạy mỗi lần khởi động, vô hại khi không có gì.
    """
    import re
    import shutil
    # Chỉ xét LẦN SINH GẦN NHẤT của mỗi bài: log được ghi nối, nên dòng MemoryError của
    # lượt cũ (đã sinh lại thành công) không được làm bài bị xoá lại ở mỗi lần khởi động.
    bad: dict[tuple[str, str], bool] = {}
    logs = sorted(LOGS.glob("4_gen_*.log"), key=lambda f: f.stat().st_mtime)
    for logf in logs:
        name = re.match(r"4_gen_(.+)_\d+\.log", logf.name).group(1)
        pid = None
        for line in logf.read_text(encoding="utf-8", errors="replace").splitlines():
            if m := re.match(r"\[\d+/\d+\] (\S+) —", line):
                pid = m.group(1)
                bad[(name, pid)] = False
            elif pid and "[chủ đề lỗi]" in line and "MemoryError" in line:
                bad[(name, pid)] = True
    purged = []
    for (name, pid), is_bad in bad.items():
        d = EVAL / name / pid
        if is_bad and (d / "_generation.json").exists():
            shutil.rmtree(d, ignore_errors=True)
            purged.append(f"{name}/{pid}")
    return purged


def status() -> None:
    cfg = load_config()
    pf = ROOT / cfg["problems_file"]
    print(f"Danh sách bài: {'có' if pf.exists() else 'CHƯA'} ({pf.name})")
    if not (EVAL / "manifest.json").exists():
        n = len(list((EVAL / "pools").glob("*.json"))) if (EVAL / "pools").exists() else 0
        print(f"Pool: {n} bài đã chọn oracle (manifest chưa có)")
        return
    ids = manifest_ids()
    print(f"Manifest: {len(ids)} bài")
    for name in ["ours"] + [a["name"] for a in cfg["ablations"]]:
        left = len(pending_generation(EVAL / name, ids))
        print(f"  sinh {name:12} {len(ids) - left}/{len(ids)}")
    for b in cfg["baselines"]:
        st = EVAL / "raw" / f"{b}_state.json"
        if st.exists():
            s = json.loads(st.read_text(encoding="utf-8"))
            print(f"  tải {b:12} {len(s['done_shards'])} shard xong, {len(s['found'])} bài")
        else:
            print(f"  tải {b:12} chưa bắt đầu")
    done = sum((EVAL / "runs" / i / "result.json").exists() for i in ids)
    print(f"  chấm             {done}/{len(ids)} bài có kết quả")
    alive = PID_FILE.exists()
    print(f"Tiến trình điều phối: {'đang chạy (pid ' + PID_FILE.read_text().strip() + ')' if alive else 'không chạy'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Điều phối thực nghiệm (resume)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.status:
        status()
        return

    cfg = load_config()
    preflight(cfg)
    PID_FILE.write_text(str(os.getpid()))
    if purged := purge_memory_casualties():
        log(f"Sinh lại {len(purged)} bài từng bị bỏ chủ đề vì thiếu RAM: {purged}")
    try:
        pf = ROOT / cfg["problems_file"]
        if not pf.exists():
            log(f"Bước 1: chọn {cfg['n_problems']} bài")
            run_step("select_problems.py", "--n", str(cfg["n_problems"]), "--out", str(pf),
                     log_name="1_select")

        log("Bước 2: oracle + pool S+/S−")
        run_step("build_pools.py", "--problems", str(pf), log_name="2_pools")
        ids = manifest_ids()
        log(f"  manifest: {len(ids)} bài")

        log("Bước 3: test mẫu của đề")
        run_step("prepare_suites.py", "--suites", "samples", log_name="3_samples")

        phases = cfg["phases"]
        if "generate" in phases:
            log("Bước 4: sinh test (ours + ablation)")
            for name, extra in [("ours", [])] + [(a["name"], a["args"]) for a in cfg["ablations"]]:
                todo = pending_generation(EVAL / name, ids)
                k = max(1, min(cfg["gen_workers"], len(todo)))
                log(f"  sinh {name}: còn {len(todo)}/{len(ids)} bài, {k} tiến trình")
                procs = [(f"sinh {name}#{w}", py(
                    "run_benchmark.py", "--manifest", "eval/manifest.json", "--phase", "generate",
                    "--out", f"eval/{name}", "--ids", ",".join(todo[w::k]),
                    "--results-file", f"results_gen_{w}.json",
                    "--files-per-family", str(cfg["files_per_family"]), *extra,
                    log_name=f"4_gen_{name}_{w}")) for w in range(k) if todo[w::k]]
                # Ablation chạy SAU ours để ours về đích sớm.
                failed = [l for l, p in procs if p.wait() != 0]
                if failed:
                    # Mã 3 = LLM không dùng được, 4 = lỗi hệ thống. Dừng hẳn.
                    for _, p in procs:
                        if p.poll() is None:
                            p.terminate()
                    raise RuntimeError(f"pha sinh dừng lỗi ({', '.join(failed)}) — xem eval/logs/4_gen_*.log; "
                                       f"sửa xong chạy lại CHAY.bat, bài dở sẽ được sinh lại")
            log("  pha sinh: XONG")

        if "fetch" in phases:
            # Tải SAU khi sinh xong, mỗi nguồn một lượt: mỗi bài baseline là một ô dữ
            # liệu cỡ trăm MB – GB — chạy chồng với pha sinh làm máy 16 GB cạn RAM.
            log("Bước 5: tải baseline đã công bố")
            for b in cfg["baselines"]:
                rc = py("fetch_baselines.py", "--source", b, log_name=f"5_fetch_{b}").wait()
                log(f"  tải {b}: xong (mã {rc})")

        if "eval" in phases:
            log("Bước 6: chấm theo đồng thuận S+")
            suites = ",".join([f"ours=eval/ours"] + [f"{a['name']}=eval/{a['name']}" for a in cfg["ablations"]]
                              + [f"{b}=eval/suites/{b}" for b in cfg["baselines"]])
            run_step("run_consensus_eval.py", "--suites", suites, "--workers", str(cfg["eval_workers"]),
                     "--max-per-family", str(cfg["files_per_family"]), log_name="6_eval")
            log(f"Báo cáo: {EVAL / 'report.md'}")
        log(f"XONG các pha {phases}. Pha kế tiếp: sửa \"phases\" trong eval/experiment.json rồi chạy lại CHAY.bat")
    except RuntimeError as e:
        log(f"DỪNG: {e}")
        sys.exit(1)
    finally:
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
