"""
Trình khách LLM (LLM client) với cơ chế lưu đệm (cache) phản hồi tùy chọn.

Bộ nhớ đệm (cache): `cache/<sha256_of_prompt>.json`

Cơ chế lưu đệm mặc định bị vô hiệu hóa; đặt `PIPELINE_CACHE=1` để kích hoạt.
"""

import contextvars
import os
import json
import threading
import hashlib
import random
import re
import time
from pathlib import Path

from openai import OpenAI

from pipelines.config import load_llm_config

CONFIG = load_llm_config()

MODEL = CONFIG.model
_client: OpenAI | None = None

CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_ENABLED = os.getenv("PIPELINE_CACHE", "0") == "1"

def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=CONFIG.base_url,
            api_key=CONFIG.api_key,
            timeout=CONFIG.timeout,
            max_retries=0,  # Retry only here, never twice in SDK + application.
        )
    return _client

# Ghi token mỗi lời gọi ra JSONL — paper phải báo chi phí sinh test mỗi bài. Đích
# ghi là biến ngữ cảnh để mỗi bài (mỗi luồng) ghi vào tệp của chính nó.
_usage_log: contextvars.ContextVar[str | None] = contextvars.ContextVar("usage_log", default=None)
_usage_lock = threading.Lock()


# Lỗi HẠ TẦNG LLM (hết hạn token, mất kết nối, quá tải sau mọi lần thử lại) của
# bài hiện tại. Pipeline sinh nuốt lỗi ở nhiều chỗ (bỏ qua chủ đề lỗi) nên bên gọi
# không thấy exception — phải đếm ở đây để không ghi nhận bộ test thiếu là kết quả
# của phương pháp. List dùng chung qua copy_context nên luồng con cũng ghi được.
_infra_failures: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "infra_failures", default=None)
_INFRA = {"AuthenticationError", "PermissionDeniedError", "RateLimitError",
          "APIConnectionError", "APITimeoutError", "InternalServerError", "NotFoundError"}


def set_usage_log(path: str | Path | None) -> None:
    """Mọi lời gọi LLM sau đó (trong ngữ cảnh hiện tại) ghi token vào `path`;
    đồng thời đặt lại bộ đếm lỗi hạ tầng."""
    _usage_log.set(str(path) if path else None)
    _infra_failures.set([] if path else None)


def infra_failures() -> list[str]:
    """Các lỗi hạ tầng LLM kể từ set_usage_log gần nhất."""
    return list(_infra_failures.get() or [])


def _note_failure(exc: Exception) -> None:
    status = getattr(exc, "status_code", None)
    if (type(exc).__name__ in _INFRA or status in (401, 403, 404, 408, 429)
            or (isinstance(status, int) and status >= 500)):
        bucket = _infra_failures.get()
        if bucket is not None:
            bucket.append(f"{type(exc).__name__}: {str(exc)[:160]}")


_ESCAPE_WRAP = re.compile(r"^\s*<escape>(.*)</escape>\s*$", re.S)
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def clean_content(text: str) -> str:
    """Gỡ lớp bọc `<escape>…</escape>` mà endpoint thêm quanh phản hồi."""
    m = _ESCAPE_WRAP.match(text)
    return m.group(1) if m else text


def parse_json(text: str):
    """
    Phản hồi chế độ JSON → đối tượng Python. Chịu được lớp bọc `<escape>`, code
    fence ```json và văn bản thừa trước/sau đối tượng JSON đầu tiên.
    """
    s = clean_content(text).strip()
    if m := _FENCE.match(s):
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
        if not starts:
            raise
        return json.JSONDecoder().raw_decode(s[min(starts):])[0]


def _record_usage(resp, kind: str) -> None:
    path = _usage_log.get()
    usage = getattr(resp, "usage", None)
    if not path or usage is None:
        return
    rec = {"t": round(time.time(), 1), "model": MODEL, "kind": kind,
           "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
           "completion_tokens": getattr(usage, "completion_tokens", 0) or 0}
    with _usage_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def usage_summary(path: str | Path) -> dict:
    """Tổng số lời gọi và token trong một tệp usage JSONL."""
    calls = prompt = completion = 0
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                calls += 1
                prompt += r.get("prompt_tokens", 0)
                completion += r.get("completion_tokens", 0)
    return {"model": MODEL, "calls": calls, "prompt_tokens": prompt,
            "completion_tokens": completion}


def _cache_path(prompt: str, temperature: float = 0.7) -> Path:
    identity = json.dumps({"version": 2, "endpoint": CONFIG.base_url, "model": MODEL,
                           "json_mode": CONFIG.json_mode, "temperature": temperature,
                           "max_tokens": CONFIG.max_tokens, "extra_body": CONFIG.extra_body,
                           "plain_hint": _PLAIN_HINT_ON, "prompt": prompt}, sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return CACHE_DIR / f"{digest}.json"

def _is_transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return (type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "RateLimitError"}
            or status in (408, 429)
            or (isinstance(status, int) and 500 <= status < 600))


def _with_retry(call):
    """Bounded backoff; configuration/authentication errors fail immediately."""
    for attempt in range(CONFIG.max_attempts):
        try:
            return call()
        except Exception as exc:
            if not _is_transient(exc) or attempt == CONFIG.max_attempts - 1:
                _note_failure(exc)
                raise
            delay = min(30, 2 ** attempt) + random.uniform(0, 1)
            print(f"  [llm retry {attempt + 1}/{CONFIG.max_attempts - 1}] "
                  f"{type(exc).__name__}; wait {delay:.1f}s", flush=True)
            time.sleep(delay)


def _request(messages: list[dict], temperature: float, *, json_mode=False):
    options = {"model": MODEL, "messages": _with_plain_hint(messages),
               "temperature": temperature}
    if CONFIG.max_tokens is not None:
        options["max_tokens"] = CONFIG.max_tokens
    if CONFIG.extra_body:
        options["extra_body"] = CONFIG.extra_body
    if json_mode and CONFIG.json_mode:
        options["response_format"] = {"type": "json_object"}
    return get_client().chat.completions.create(**options)


# Model ChatGPT web mới trả lời bằng cú pháp hiển thị của giao diện (<text …>{`…`}</text>,
# <CodeBlock …>). Dặn trả văn bản thuần ở đầu tin nhắn người dùng đầu tiên; extract_tag
# vẫn gỡ lớp bọc nếu model không nghe. Tắt bằng LLM_PLAIN_TEXT_HINT=0.
PLAIN_TEXT_HINT = (
    "FORMAT RULE: Reply in raw plain text only. Do not use any UI components or "
    "rich-text markup such as <text>, <CodeBlock>, or {`...`} wrappers. Write any "
    "requested XML-style tags (e.g. <generator_cpp>, <commands>) literally, exactly "
    "as specified.\n\n"
)
_PLAIN_HINT_ON = os.getenv("LLM_PLAIN_TEXT_HINT", "1") != "0"


def _with_plain_hint(messages: list[dict]) -> list[dict]:
    if not _PLAIN_HINT_ON:
        return messages
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if not m["content"].startswith(PLAIN_TEXT_HINT):
                m["content"] = PLAIN_TEXT_HINT + m["content"]
            break
    return out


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
        cp = _cache_path(prompt, temperature)
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))

    messages = [{"role": "system", "content": "Return valid JSON only, without Markdown."},
                {"role": "user", "content": prompt}]
    resp = _with_retry(lambda: _request(messages, temperature, json_mode=True))

    _record_usage(resp, "json")
    result = parse_json(resp.choices[0].message.content or "")

    if CACHE_ENABLED:
        cp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    return result

def chat_text(prompt: str, temperature: float = 0.7) -> str:
    """
    Gọi GPT trả về VĂN BẢN THÔ, không ép `json_object`.

    Dùng cho prompt sinh ra phần lý luận Markdown rồi mới tới một mảng JSON ở
    cuối (kế hoạch pattern ẩn). `chat_json` không dùng được vì `json_object` bắt
    buộc phản hồi là một đối tượng JSON duy nhất, sẽ cắt mất phần Markdown.
    """
    return chat_messages([{"role": "user", "content": prompt}], temperature)


def chat_messages(messages: list[dict], temperature: float = 0.7) -> str:
    """
    Hội thoại nhiều lượt, trả VĂN BẢN THÔ.

    Agent generator/validator testlib dùng hàm này để PHẢN TƯ: mỗi vòng sửa gửi
    [nhiệm vụ, câu trả lời trước, phản hồi lỗi] — LLM thấy chính mã mình viết và
    lỗi của nó, thay vì viết lại từ đầu mà không biết đã sai ở đâu.

    Cùng cơ chế thử lại với backoff lũy thừa như `chat_json`. Endpoint báo 413 (hội
    thoại quá dài — lịch sử các vòng sửa dồn lại) thì rút gọn rồi gọi lại, xem
    `_shrink_messages`, thay vì bỏ cả vòng sửa.
    """
    msgs = messages
    for _ in range(6):
        try:
            resp = _with_retry(lambda: _request(msgs, temperature))
            break
        except Exception as e:
            if not _is_too_long(e):
                raise
            shorter = _shrink_messages(msgs)
            if shorter is None:
                raise
            print(f"  [llm 413 quá dài] rút gọn hội thoại {len(msgs)}→{len(shorter)} tin, "
                  f"{sum(len(m['content']) for m in msgs)}→{sum(len(m['content']) for m in shorter)} ký tự",
                  flush=True)
            msgs = shorter
    else:
        raise RuntimeError("hội thoại vẫn quá dài sau khi rút gọn")
    _record_usage(resp, "messages")
    return clean_content(resp.choices[0].message.content or "")


def _is_too_long(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 413 or "input_too_large" in str(exc) \
        or "message_length_exceeds_limit" in str(exc)


def _shrink_messages(messages: list[dict]) -> list[dict] | None:
    """
    Bản ngắn hơn của hội thoại: trước hết bỏ các lượt CŨ ở giữa (giữ tin nhiệm vụ đầu
    tiên + câu trả lời gần nhất + phản hồi gần nhất); đã gọn rồi thì cắt phần GIỮA của
    tin dài nhất còn 60% (giữ đầu và đuôi — đầu là yêu cầu, đuôi là lỗi mới nhất).
    """
    if len(messages) > 3:
        return [messages[0]] + messages[-2:]
    i = max(range(len(messages)), key=lambda k: len(messages[k].get("content") or ""))
    text = messages[i].get("content") or ""
    if len(text) < 4000:
        return None
    keep = int(len(text) * 0.3)
    out = [dict(m) for m in messages]
    out[i]["content"] = text[:keep] + "\n\n[... truncated ...]\n\n" + text[-keep:]
    return out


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


def extract_tag(text: str, tag: str) -> str | None:
    """
    Nội dung của thẻ `<tag>…</tag>` XUẤT HIỆN CUỐI CÙNG, bỏ fence ``` nếu có.

    Mã C++ trả trong thẻ thay vì chuỗi JSON: nhét mã nguồn vào JSON rất hay hỏng
    escape (dấu nháy, `\\n` trong printf). Lấy lần xuất hiện cuối vì LLM hay nhắc
    tên thẻ trong phần suy luận trước khi viết câu trả lời thật.
    """
    raw = text
    text = _unwrap_markup(text)
    close = f"</{tag}>"
    end = text.rfind(close)
    if end >= 0:
        start = text.rfind(f"<{tag}>", 0, end)
    else:
        # Thẻ không được đóng (LLM quên, hoặc câu trả lời bị cắt): lấy từ thẻ mở
        # cuối cùng tới thẻ mở kế tiếp ở đầu dòng, hoặc tới hết văn bản.
        start = text.rfind(f"<{tag}>")
        if start >= 0:
            nxt = re.search(r"^<[a-z_]+>", text[start + len(tag) + 2:], re.MULTILINE)
            end = start + len(tag) + 2 + nxt.start() if nxt else len(text)
    if start < 0:
        return _code_block_fallback(raw, tag)
    body = text[start + len(tag) + 2:end].strip("\n")
    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        body = "\n".join(lines)
    return body.strip() + "\n" if body.strip() else None


# Model ChatGPT web mới bỏ qua thẻ yêu cầu (<generator_cpp>, <commands>…) và trả
# mã trong khối hiển thị của giao diện: <CodeBlock language="cpp" editable>…</CodeBlock>
# hoặc fence ```cpp. Thiếu thẻ thì lấy khối CUỐI CÙNG đúng ngôn ngữ của thẻ đó.
_TAG_LANGS = {
    "generator_cpp": ("cpp", "c++", "cc"),
    "validator_cpp": ("cpp", "c++", "cc"),
    "commands": ("bash", "sh", "shell", "console", "text"),
}
_TEXT_WRAPPED = re.compile(r"<text\b[^>]*>\{`(.*?)`\}</text>", re.S)
_MARKUP_TAG = re.compile(r"</?(?:text|CodeBlock)\b[^>]*>")


def _unwrap_markup(text: str) -> str:
    """Gỡ lớp hiển thị của ChatGPT web: `<text preserveWhitespace>{`<tag>`}</text>` → `<tag>`,
    bỏ thẻ mở/đóng `<CodeBlock …>` và `<text …>` (giữ nội dung bên trong)."""
    if "<text" not in text and "<CodeBlock" not in text:
        return text
    return _MARKUP_TAG.sub("", _TEXT_WRAPPED.sub(r"\1", text))


_CODEBLOCK = re.compile(r'<CodeBlock\b[^>]*?language="([^"]*)"[^>]*>\n?(.*?)</CodeBlock>', re.S)
_FENCE_BLOCK = re.compile(r"^```([\w+-]*)[^\n]*\n(.*?)^```", re.S | re.M)


def _code_block_fallback(text: str, tag: str) -> str | None:
    langs = _TAG_LANGS.get(tag)
    if not langs:
        return None
    blocks = [(m.start(), m.group(1), m.group(2)) for m in _CODEBLOCK.finditer(text)]
    blocks += [(m.start(), m.group(1), m.group(2)) for m in _FENCE_BLOCK.finditer(text)]
    hits = [b for pos, lang, b in sorted(blocks) if lang.strip().lower() in langs]
    if not hits or not hits[-1].strip():
        return None
    return hits[-1].strip() + "\n"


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