"""Test the public client against a local OpenAI-compatible HTTP server."""

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from pipelines import llm
from pipelines.config import load_llm_config


@pytest.fixture
def endpoint(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"id": "test", "object": "chat.completion", "created": 0,
                               "model": "test-model", "choices": [{"index": 0,
                               "finish_reason": "stop", "message": {"role": "assistant",
                               "content": '{"ok": true}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(llm, "CONFIG", replace(llm.CONFIG,
                        base_url=f"http://127.0.0.1:{server.server_port}/v1",
                        model="test-model", max_tokens=123, extra_body={"seed": 42}))
    monkeypatch.setattr(llm, "MODEL", "test-model")
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setattr(llm, "CACHE_ENABLED", False)
    try:
        yield requests
    finally:
        if llm._client:
            llm._client.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_text_and_json_use_configured_endpoint(endpoint):
    assert llm.chat_text("hello") == '{"ok": true}'
    assert llm.chat_json("return JSON") == {"ok": True}
    assert len(endpoint) == 2
    for path, body in endpoint:
        assert path == "/v1/chat/completions"
        assert body["model"] == "test-model"
        assert body["max_tokens"] == 123 and body["seed"] == 42
    assert "response_format" not in endpoint[0][1]
    assert endpoint[1][1]["response_format"] == {"type": "json_object"}


def test_server_without_json_mode(endpoint, monkeypatch):
    monkeypatch.setattr(llm, "CONFIG", replace(llm.CONFIG, json_mode=False))
    assert llm.chat_json("return JSON") == {"ok": True}
    assert "response_format" not in endpoint[0][1]


def test_retry_is_bounded_and_404_fails_immediately(monkeypatch):
    monkeypatch.setattr(llm, "CONFIG", replace(llm.CONFIG, max_attempts=3))
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    calls = []

    class Failure(Exception):
        status_code = 503

    def fail():
        calls.append(1)
        raise Failure()

    with pytest.raises(Failure):
        llm._with_retry(fail)
    assert len(calls) == 3
    calls.clear()
    Failure.status_code = 404
    with pytest.raises(Failure):
        llm._with_retry(fail)
    assert len(calls) == 1


def test_cache_separates_models_endpoints_and_parameters(monkeypatch):
    original = llm._cache_path("prompt")
    assert original != llm._cache_path("prompt", 0)
    monkeypatch.setattr(llm, "MODEL", "another-model")
    assert original != llm._cache_path("prompt")
    monkeypatch.setattr(llm, "MODEL", llm.CONFIG.model)
    monkeypatch.setattr(llm, "CONFIG", replace(llm.CONFIG, base_url="http://other:8000/v1"))
    assert original != llm._cache_path("prompt")


def test_profile_and_environment_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr("pipelines.config.load_dotenv", lambda *a, **kw: None)
    for key in list(__import__("os").environ):
        if key.startswith(("LLM_", "OPENAI_")):
            monkeypatch.delenv(key)
    profiles = tmp_path / "profiles.toml"
    profiles.write_text('[profiles.example]\nmodel="profile-model"\nbase_url="http://localhost:9999/v1"\n', encoding="utf-8")
    monkeypatch.setenv("LLM_PROFILES_FILE", str(profiles))
    monkeypatch.setenv("LLM_PROFILE", "example")
    assert load_llm_config().model == "profile-model"
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    assert load_llm_config().model == "environment-model"
    monkeypatch.setenv("LLM_TIMEOUT", "0")
    with pytest.raises(ValueError):
        load_llm_config()
