"""
Giai đoạn 4 — Tổng hợp Bộ sinh theo CHỦ ĐỀ (testlib).

MỘT chủ đề taxonomy = MỘT generator C++ dùng testlib. Mỗi họ kiểm thử (case)
trong chủ đề là một NHÁNH của chuỗi `if (type == "...") ... else if ...`, chọn
bằng tham số dòng lệnh `-type`. Test được sinh bằng các lệnh cmd:

    ./gen -type max_random -n 100000
    ./gen -type all_equal -n 5 -v 7

testlib băm TOÀN BỘ argv làm seed, nên cùng một lệnh luôn cho cùng một test và
hai lệnh khác nhau cho hai test khác nhau — tái lập được mà không cần biến môi
trường TEST_INDEX như bộ sinh Python cũ. Cần thêm test cho một case thì chèn
nhãn seed `r<k>` ngay sau tên chương trình (xem `with_seed_label`).

- render_theme_task()  — prompt cho Generator Agent của một chủ đề.
- parse_commands()     — tách các dòng `./gen ...` thành danh sách tham số.
- plan_type_commands() — chọn đúng K lệnh cho mỗi case (rải đều + nhãn seed).
- run_commands()       — chạy generator trên máy chấm local, biên dịch MỘT lần.
- save_theme_generator() / save_family_tests() — lưu tạo phẩm.
"""

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from .execution import run_testlib
from .llm import render_prompt

GENERATOR_CPU_S = 15.0
GENERATOR_MEMORY_KB = 1_024_000
STDOUT_SIZE_LIMIT = 200_000_000     # 200 MB
ORACLE_PROMPT_LIMIT = 6000          # ký tự
MAX_ARGS_PER_COMMAND = 64
_FORBIDDEN = set("|<>;&`$\"'\\")
PROGRAM_NAMES = ("./gen", "gen", "./generator", "generator")


@dataclass
class GenOutcome:
    args: list[str]
    ok: bool
    stdout: str = ""
    error: str = ""

    @property
    def command(self) -> str:
        return "./gen " + " ".join(self.args)


def type_id(name: str, used: set[str]) -> str:
    """Tên case → id dùng cho `-type` (chữ thường, a-z0-9_), duy nhất trong chủ đề."""
    base = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:40] or "case"
    tid, k = base, 2
    while tid in used:
        tid, k = f"{base}_{k}", k + 1
    used.add(tid)
    return tid


def render_theme_task(problem_statement: str, theme: str, typed_specs: list[tuple[str, dict]],
                      oracle_code: str, oracle_lang: str, validator_code: str,
                      per_type: int, feedback: str = "") -> str:
    """Prompt cho Generator Agent: một chủ đề, nhiều case, một generator."""
    if len(oracle_code) > ORACLE_PROMPT_LIMIT:
        oracle_code = oracle_code[:ORACLE_PROMPT_LIMIT] + "\n...[TRUNCATED]"
    blocks = []
    for tid, spec in typed_specs:
        blocks.append(f"### -type {tid}\n```json\n"
                      f"{json.dumps(spec, ensure_ascii=False, indent=2)}\n```")
    return render_prompt(
        "theme_generator",
        problem_statement=problem_statement,
        oracle_code=oracle_code or "(not provided)",
        oracle_lang=oracle_lang or "unknown",
        validator_cpp=validator_code or "(no validator — respect every constraint yourself)",
        theme=theme,
        types_block="\n\n".join(blocks),
        per_type=str(per_type),
        feedback=feedback,
    )


def parse_commands(text: str) -> tuple[list[list[str]], list[str]]:
    """
    Tách các dòng `./gen -type x -n 10` thành danh sách tham số.

    Trả (lệnh hợp lệ, lỗi từng dòng bị loại). Ký tự shell bị cấm vì lệnh không
    chạy qua shell — thấy `>` hay `|` nghĩa là LLM hiểu sai định dạng, nên báo lại
    thay vì âm thầm xử lý.
    """
    commands, errors, seen = [], [], set()
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        if any(c in _FORBIDDEN for c in line):
            errors.append(f"`{line}`: shell characters (| < > ; & ` $ quotes) are not allowed")
            continue
        parts = shlex.split(line)
        if not parts or parts[0] not in PROGRAM_NAMES:
            errors.append(f"`{line}`: a command must start with ./gen")
            continue
        args = parts[1:]
        if len(args) > MAX_ARGS_PER_COMMAND:
            errors.append(f"`{line}`: too many arguments")
            continue
        if tuple(args) in seen:
            errors.append(f"`{line}`: duplicate of an earlier command (it would produce the same test)")
            continue
        seen.add(tuple(args))
        commands.append(args)
    return commands, errors


def command_type(args: list[str]) -> str | None:
    """Giá trị của `-type` trong một lệnh (chấp nhận cả `-type=x`)."""
    for i, a in enumerate(args):
        if a in ("-type", "--type") and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(("-type=", "--type=")):
            return a.split("=", 1)[1]
    return None


def with_seed_label(args: list[str], rep: int) -> list[str]:
    """
    Cùng lệnh, seed khác. Nhãn `r<k>` chèn NGAY SAU tên chương trình: testlib bỏ
    qua token không có '-' ở đó, còn nối vào CUỐI thì nó có thể bị hiểu là giá
    trị của cờ đứng trước (`-big r1` → big="r1").
    """
    return list(args) if rep == 0 else [f"r{rep}", *args]


def evenly_spaced(n: int, k: int) -> list[int]:
    """k chỉ số rải đều trên [0, n) — giữ cả lệnh đầu (nhỏ) lẫn lệnh cuối (lớn)."""
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n - 1]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def plan_type_commands(commands: list[list[str]], k: int) -> list[list[str]]:
    """
    Đúng K lệnh cho một case. Dư thì chọn rải đều (LLM xếp nhỏ → lớn, cắt đầu
    sẽ mất các test lớn); thiếu thì lặp lại các lệnh với nhãn seed mới.
    """
    if not commands:
        return []
    if len(commands) >= k:
        return [commands[i] for i in evenly_spaced(len(commands), k)]
    planned = list(commands)
    rep = 1
    while len(planned) < k:
        for c in commands:
            if len(planned) >= k:
                break
            planned.append(with_seed_label(c, rep))
        rep += 1
    return planned


def run_commands(generator_code: str, args_list: list[list[str]]) -> tuple[str | None, list[GenOutcome]]:
    """
    Chạy generator với từng bộ tham số trên máy chấm local (biên dịch MỘT lần).
    Trả (lỗi biên dịch | None, kết quả từng lệnh).
    """
    if not args_list:
        return None, []
    res = run_testlib(generator_code, args_list=args_list,
                      cpu_time_limit=GENERATOR_CPU_S, memory_limit_kb=GENERATOR_MEMORY_KB)
    if not res["compile_ok"]:
        return res["compile_output"] or "compile failed", []

    outcomes = []
    for args, r in zip(args_list, res["results"]):
        out = r.get("stdout", "") or ""
        if not r.get("ok"):
            status = r.get("status", "?")
            detail = (r.get("stderr") or "").strip()[:600]
            outcomes.append(GenOutcome(args, False, error=f"{status}: {detail}"))
        elif not out.strip():
            outcomes.append(GenOutcome(args, False, error="the generator printed nothing"))
        elif len(out.encode("utf-8", "replace")) > STDOUT_SIZE_LIMIT:
            outcomes.append(GenOutcome(args, False,
                                       error=f"output exceeds {STDOUT_SIZE_LIMIT // 1_000_000} MB"))
        else:
            outcomes.append(GenOutcome(args, True, stdout=out))
    return None, outcomes


def excerpt(text: str, limit: int = 400) -> str:
    return text if len(text) <= limit else text[:limit] + "\n...(truncated)"


def save_theme_generator(theme_dir: Path, generator_code: str,
                         commands_by_type: dict[str, list[list[str]]], analysis: str = "") -> None:
    """`<chủ đề>/_generator.cpp` + `<chủ đề>/commands.txt` (lệnh THỰC SỰ dùng, theo case)."""
    theme_dir.mkdir(parents=True, exist_ok=True)
    (theme_dir / "_generator.cpp").write_text(generator_code, encoding="utf-8", newline="\n")
    lines = []
    for tid, cmds in commands_by_type.items():
        lines.append(f"# -type {tid}")
        lines += ["./gen " + " ".join(c) for c in cmds]
    (theme_dir / "commands.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if analysis:
        (theme_dir / "_analysis.txt").write_text(analysis, encoding="utf-8", newline="\n")


def save_family_tests(family_dir: Path, spec: dict, tid: str, commands: list[list[str]],
                      inputs: list[str], outputs: list[str]) -> None:
    """
    Lưu test của MỘT case: input_i.txt + _audit.json (spec, lệnh sinh, băm output oracle).

    KHÔNG ghi output_i.txt: đáp án lúc chấm là output đa số của pool S+ (giao thức
    đồng thuận), output oracle không được dùng — ghi ra chỉ tốn ổ (~20% dung lượng
    bộ test). Giữ băm token để đối chiếu oracle với đa số S+ khi phân tích.
    """
    from .consensus import token_digest
    family_dir.mkdir(parents=True, exist_ok=True)
    for i, inp in enumerate(inputs[:len(outputs)]):
        # newline="": giữ nguyên LF — mặc định Windows ghi CRLF, và input()
        # của Python trong container Linux sẽ giữ lại CR (xem run_dataset_tests).
        (family_dir / f"input_{i}.txt").write_text(inp, encoding="utf-8", newline="")
    audit = {
        "family_spec": spec,
        "family_name": spec.get("name", ""),
        "generator": "../_generator.cpp",
        "type": tid,
        "commands": ["./gen " + " ".join(c) for c in commands],
        "oracle_outputs": [{"digest": token_digest(o), "bytes": len(o.encode("utf-8"))}
                           for o in outputs],
    }
    (family_dir / "_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
