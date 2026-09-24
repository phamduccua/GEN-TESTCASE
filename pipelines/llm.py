"""
Trình khách LLM (LLM client) với cơ chế lưu đệm (cache) phản hồi tùy chọn.

Bộ nhớ đệm (cache): `cache/<sha256_of_prompt>.json`

Cơ chế lưu đệm mặc định bị vô hiệu hóa; đặt `PIPELINE_CACHE=1` để kích hoạt.
"""

import os
import json
import hashlib
import random
import time
from pathlib import Path

from openai import OpenAI

MODEL = "gpt-4o-mini"
_client: OpenAI | None = None

CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_ENABLED = os.getenv("PIPELINE_CACHE", "0") == "1"

def get_client() -> OpenAI:
    global _client
    if _client is None:
        key = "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"
        _client = OpenAI(api_key=key)
    return _client

def _cache_path(prompt: str) -> Path:
    digest = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{digest}.json"

MAX_RETRIES = 6
BASE_BACKOFF = 2.0


def _is_transient(exc: Exception) -> bool:
    """
    Lỗi tạm thời (429 rate limit, 5xx, đứt kết nối) — phải thử lại chứ KHÔNG
    được để trôi xuống dưới. Khi chạy benchmark hàng trăm bài với nhiều luồng,
    429 là chuyện thường; nếu coi nó như lỗi thật thì kết quả rỗng sẽ bị các
    tầng trên diễn giải nhầm thành "đề không có ràng buộc / không có sample".
    """
    name = type(exc).__name__
    if name in ("RateLimitError", "APIConnectionError", "APITimeoutError",
                "InternalServerError", "APIStatusError"):
        return True
    status = getattr(exc, "status_code", None)
    return status == 429 or (isinstance(status, int) and 500 <= status < 600)


def chat_json(prompt: str, temperature: float = 0.7) -> dict:
    """
    Gọi GPT với `response_format=json_object`.

    Trả về một từ điển (dict) đã được phân tích (parse), hoặc một danh sách được bao bọc dưới dạng `{"data": [...]}`.

    Tự thử lại với backoff lũy thừa khi gặp lỗi tạm thời; hết lượt thì ném
    exception ra ngoài để bên gọi biết mà xử lý, tuyệt đối không trả về rỗng.

    Lưu đệm (cache) phản hồi nếu `PIPELINE_CACHE=1`.
    """
    if CACHE_ENABLED:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cp = _cache_path(prompt)
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))

    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = get_client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            break
        except Exception as e:
            last = e
            if not _is_transient(e) or attempt == MAX_RETRIES - 1:
                raise
            delay = BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 1)
            print(f"  [llm retry {attempt + 1}/{MAX_RETRIES - 1}] "
                  f"{type(e).__name__}, chờ {delay:.1f}s", flush=True)
            time.sleep(delay)
    else:                                   # pragma: no cover — vòng lặp luôn break hoặc raise
        raise last                          # type: ignore[misc]

    text = resp.choices[0].message.content
    result = json.loads(text)

    if CACHE_ENABLED:
        cp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    return result

def chat_text(prompt: str, temperature: float = 0.7) -> str:
    """
    Gọi GPT trả về VĂN BẢN THÔ, không ép `json_object`.

    Dùng cho prompt sinh ra phần lý luận Markdown rồi mới tới một mảng JSON ở
    cuối (kế hoạch pattern ẩn). `chat_json` không dùng được vì `json_object` bắt
    buộc phản hồi là một đối tượng JSON duy nhất, sẽ cắt mất phần Markdown.

    Cùng cơ chế thử lại với backoff lũy thừa như `chat_json`.
    """
    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = get_client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last = e
            if not _is_transient(e) or attempt == MAX_RETRIES - 1:
                raise
            delay = BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 1)
            print(f"  [llm retry {attempt + 1}/{MAX_RETRIES - 1}] "
                  f"{type(e).__name__}, chờ {delay:.1f}s", flush=True)
            time.sleep(delay)
    raise last                              # type: ignore[misc]


def extract_json_array(text: str) -> list:
    """
    Lấy MẢNG JSON các OBJECT trong một khối văn bản (Markdown + mảng ở cuối).

    Phần lý luận phía trên cũng chứa dấu ngoặc vuông (danh sách id `[G1, I2, F5]`)
    và bản thân mỗi object còn có mảng con (`"targets":["I2"]`). Nên không thể chỉ
    bám dấu `[` đầu hay cuối. Chiến lược: thử parse một mảng cân bằng bắt đầu ở MỌI
    vị trí `[`, thu mọi mảng hợp lệ, rồi CHỌN mảng chứa nhiều phần tử là object
    nhất (mảng kết quả thật), hoà thì lấy mảng dài nhất. Bỏ qua ngoặc trong chuỗi.
    """
    best: list = []
    best_score = (-1, -1)                   # (số object, độ dài span)
    for start, ch0 in enumerate(text):
        if ch0 != "[":
            continue
        depth = 0
        in_str = False
        esc = False
        for j in range(start, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        val = json.loads(text[start:j + 1])
                    except json.JSONDecodeError:
                        val = None
                    if isinstance(val, list):
                        n_obj = sum(1 for x in val if isinstance(x, dict))
                        score = (n_obj, j - start)
                        if score > best_score:
                            best_score, best = score, val
                    break
    return best


def load_prompt(name: str) -> str:
    """Tải một mẫu prompt (prompt template) từ `prompts/<name>.txt`."""
    path = Path(__file__).parent.parent / "prompts" / f"{name}.txt"
    return path.read_text(encoding="utf-8")

def render_prompt(name: str, **kwargs) -> str:
    """
    Tải prompt và thay thế các placeholder bằng cách sử dụng str.replace() thuần túy.

    Không giống như .format(), phương thức này KHÔNG diễn giải
    {json_example_braces} như các trường định dạng (format fields) —
    chỉ các placeholder được đặt tên một cách tường minh thông qua kwargs
    mới được thay thế.
    Hãy sử dụng hàm này thay cho load_prompt(...).format(...) ở mọi nơi.
    """
    text = load_prompt(name)
    for key, value in kwargs.items():
        text = text.replace("{" + key + "}", str(value))
    return text