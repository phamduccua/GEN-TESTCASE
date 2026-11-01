"""Shared configuration for direct scripts and the cross-platform launcher."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str
    api_key: str
    timeout: float
    max_attempts: int
    json_mode: bool
    max_tokens: int | None
    extra_body: dict


def load_llm_config() -> LLMConfig:
    # Explicit process variables take precedence over the repo's .env file.
    load_dotenv(ROOT / ".env", override=False)
    profile = os.getenv("LLM_PROFILE", "local")
    profile_path = Path(os.getenv("LLM_PROFILES_FILE", "config/llm.toml"))
    if not profile_path.is_absolute():
        profile_path = ROOT / profile_path
    with profile_path.open("rb") as stream:
        profiles = tomllib.load(stream).get("profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown LLM_PROFILE {profile!r}; available: {', '.join(profiles)}")
    values = profiles[profile]

    def value(env, key, default=None):
        return os.environ.get(env, values.get(key, default))

    model = str(value("LLM_MODEL", "model", "")).strip()
    base_url = str(value("LLM_BASE_URL", "base_url",
                         os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1"))).rstrip("/")
    # Legacy environment variables remain supported when LLM_* is absent.
    if "LLM_BASE_URL" not in os.environ and os.getenv("OPENAI_BASE_URL"):
        base_url = os.environ["OPENAI_BASE_URL"].rstrip("/")
    parsed = urlsplit(base_url)
    if not model or parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Set a non-empty LLM_MODEL and a valid http(s) LLM_BASE_URL")
    timeout = float(value("LLM_TIMEOUT", "timeout", 120))
    attempts = int(value("LLM_MAX_ATTEMPTS", "max_attempts", 4))
    tokens = value("LLM_MAX_TOKENS", "max_tokens")
    tokens = int(tokens) if tokens not in (None, "") else None
    if not math.isfinite(timeout) or timeout <= 0 or attempts < 1 or (tokens is not None and tokens < 1):
        raise ValueError("LLM_TIMEOUT, LLM_MAX_ATTEMPTS and LLM_MAX_TOKENS must be positive")
    raw_json = str(value("LLM_JSON_MODE", "json_mode", True)).lower()
    if raw_json not in ("true", "false", "1", "0"):
        raise ValueError("LLM_JSON_MODE must be true/false or 1/0")
    extra = value("LLM_EXTRA_BODY", "extra_body", {})
    if isinstance(extra, str):
        extra = json.loads(extra)
    if not isinstance(extra, dict):
        raise ValueError("LLM_EXTRA_BODY must be a JSON object")
    if set(extra) & {"model", "messages", "temperature", "response_format", "max_tokens", "stream"}:
        raise ValueError("LLM_EXTRA_BODY cannot override standard request fields")
    return LLMConfig(model, base_url,
                     os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "local",
                     timeout, attempts, raw_json in ("true", "1"), tokens, extra)
