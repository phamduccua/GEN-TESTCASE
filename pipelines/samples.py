"""
Tách test mẫu (Input/Output) khỏi đề Codeforces trong Code-Contests-Plus — tất định,
không gọi LLM.

Đề trong dataset có dạng văn bản phẳng:

    ...
    Examples            (hoặc "Example")

    Input

    5 4
    2 1

    Output

    1
    ...
    Note
    ...

Đánh giá đồng thuận dùng test mẫu cho hai việc: cổng tái lập môi trường (S+ trượt
test mẫu → không tái lập được ở máy ta) và TNR_hard (S− đã qua test mẫu). Dùng LLM
để trích ở đây thì kết quả phụ thuộc phiên bản model — không chấp nhận được cho
một phép đo trong paper.
"""

from __future__ import annotations

import html
import re

_HEADER = re.compile(r"^\s*Examples?\s*$", re.M)
_STOP = {"Note", "Notes", "Explanation"}


def parse_samples(description: str) -> list[tuple[str, str]]:
    """Trả danh sách (input, output) theo thứ tự trong đề; rỗng nếu không tách được."""
    heads = list(_HEADER.finditer(description or ""))
    if not heads:
        return []
    lines = description[heads[-1].end():].split("\n")

    pairs: list[tuple[str, str]] = []
    mode, buf, cur_in = None, [], None

    def _flush():
        nonlocal cur_in
        text = "\n".join(buf).strip("\n")
        if mode == "in":
            cur_in = text
        elif mode == "out" and cur_in is not None:
            # Đề trong dataset còn thực thể HTML (&lt; &gt; &amp;) — 1140_B có "&lt;&gt;".
            pairs.append((html.unescape(cur_in) + "\n", html.unescape(text) + "\n"))
            cur_in = None

    for line in lines:
        tag = line.strip()
        if tag in ("Input", "Output") or tag in _STOP:
            _flush()
            buf = []
            if tag in _STOP:
                mode = None
                break
            mode = "in" if tag == "Input" else "out"
            continue
        if mode:
            buf.append(line.rstrip())
    else:
        _flush()

    # Một cặp rỗng gần như chắc là tách hỏng (đề lạ) — bỏ cả bài còn hơn dùng sai.
    if any(not i.strip() or not o.strip() for i, o in pairs):
        return []
    return pairs
