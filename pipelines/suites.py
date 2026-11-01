"""
Bố cục chung cho MỌI bộ test được đánh giá (ours / ccplus / hardtests / samples).

Đánh giá đồng thuận chỉ cần INPUT — đáp án do đa số S+ quyết định — nên mọi bộ
test, dù đến từ đâu, được quy về:

    <root>/<ID>/.../input_*.txt   (+ _audit.json ở thư mục family nếu có, cho ours)

Output đi kèm trong dataset gốc (parquet CC+/HardTests, output_*.txt của oracle)
cố ý bị BỎ QUA: đáp án từ các nguồn khác nhau sẽ làm chênh lệch đến từ nguồn đáp
án thay vì từ sức mạnh bộ test.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class SuiteTest:
    name: str                       # đường dẫn tương đối trong bộ, vd "boundary/03_x/input_1.txt"
    input_path: str
    meta: dict = field(default_factory=dict)


def write_suite(root: Path, pid: str, inputs: Iterable[str], meta: dict | None = None) -> Path:
    """
    Ghi lại từ đầu thư mục <root>/<pid> với input_000.txt... và _source.json.

    `inputs` có thể là generator (ghi từng test ngay khi có). _source.json ghi SAU
    CÙNG: thiếu nó nghĩa là bộ test chưa ghi xong.
    """
    d = root / pid
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    n = 0
    for n, text in enumerate(inputs, 1):
        # newline="": giữ nguyên "\n" — Windows đổi thành "\r\n" làm lời giải đúng WA.
        (d / f"input_{n - 1:03d}.txt").write_text(text, encoding="utf-8", newline="")
    (d / "_source.json").write_text(json.dumps({"n_tests": n, **(meta or {})},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def _family_meta(family_dir: Path) -> dict:
    audit = family_dir / "_audit.json"
    if not audit.exists():
        return {}
    try:
        spec = json.loads(audit.read_text(encoding="utf-8")).get("family_spec") or {}
    except (OSError, ValueError):
        return {}
    return {"theme": family_dir.parent.name,
            "taxonomy_key": spec.get("taxonomy_key") or f"(hidden) {spec.get('name', '')}",
            "scale": spec.get("scale", ""), "priority": spec.get("priority", "")}


def scan_suite(problem_dir: Path, max_per_family: int = 0) -> list[SuiteTest]:
    """
    Mọi input_*.txt dưới `problem_dir`, thứ tự tất định. Bỏ thư mục bắt đầu bằng "_".

    `max_per_family > 0` cắt số tệp mỗi thư mục (trừ family scale "small" — giá trị
    của nó nằm ở số lượng cấu trúc nhỏ, giữ đúng quy ước của run_benchmark).
    """
    if not problem_dir.is_dir():
        return []
    tests: list[SuiteTest] = []
    by_dir: dict[Path, list[Path]] = {}
    for p in sorted(problem_dir.rglob("input_*.txt")):
        rel = p.relative_to(problem_dir)
        if any(part.startswith("_") for part in rel.parts[:-1]):
            continue
        by_dir.setdefault(p.parent, []).append(p)
    for d in sorted(by_dir):
        meta = _family_meta(d)
        rel_dir = d.relative_to(problem_dir).parts
        if len(rel_dir) >= 2 and "theme" not in meta:      # <chủ đề>/<family>/ thiếu _audit.json
            meta = {"theme": rel_dir[0]}
        files = by_dir[d]
        if max_per_family > 0 and meta.get("scale") != "small":
            files = files[:max_per_family]
        for p in files:
            tests.append(SuiteTest(p.relative_to(problem_dir).as_posix(), str(p), meta))
    return tests
