"""Tests for API-backed providers (api_providers.toml passthrough)."""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["WRAPPER_API_KEY"] = "test-key"  # force: the dev shell may export the real key

import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

CONFIG = """
[providers.zai]
base_url = "https://api.z.ai/api/coding/paas/v4"
api_key = "sk-zai-test"
max_concurrency = 2
timeout_s = 60

[providers.zai.models]
"glm-5.4" = { context_length = 200000, supports_reasoning = true }
"glm-5.3-flash" = { context_length = 200000 }

[providers.other]
base_url = "http://127.0.0.1:9"
api_key = "sk-other"

[providers.other.models]
"../evil" = { context_length = 1000 }
"glm-5.4" = { context_length = 1000 }
"glm-5" = { "3-flash" = { context_length = 999 } }
"""


@pytest.fixture()
def api_registry(tmp_path, monkeypatch):
    cfg = tmp_path / "api_providers.toml"
    cfg.write_text(CONFIG)
    monkeypatch.setattr(main, "API_PROVIDERS_FILE", cfg)
    monkeypatch.setattr(main, "_api_registry_mtime", None)
    return main.scan_api_registry()


@pytest.fixture()
def client():
    return None


def test_scan_api_registry_parses_and_excludes_duplicates_and_invalid(api_registry):
    # duplicate id across two VALID providers must be excluded entirely
    assert "glm-5.4" not in api_registry
    assert "glm-5.3-flash" in api_registry
    entry = api_registry["glm-5.3-flash"]
    assert entry["provider"] == "zai"
    assert entry["base_url"] == "https://api.z.ai/api/coding/paas/v4"
    assert entry["api_key"] == "sk-zai-test"
    assert entry["context_length"] == 200000
    assert entry["supports_tools"] is True
    # invalid identifier (path traversal) excluded
    assert "../evil" not in api_registry
    # unquoted dotted table header producing a nested table is not a model
    assert "glm-5" not in api_registry


def test_models_endpoint_lists_api_models(api_registry):
    client = TestClient(main.app)
    r = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert "glm-5.3-flash" in ids
    glm = next(m for m in r.json()["data"] if m["id"] == "glm-5.3-flash")
    assert glm["owned_by"] == "zai"
    assert glm["context_length"] == 200000
    assert glm["supports_tools"] is True


def test_passthrough_nonstream(api_registry, monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"choices": [{"message": {"content": "hola"}}]})

    real_client = httpx.AsyncClient

    def factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), timeout=kwargs.get("timeout"))

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    client = TestClient(main.app)
    body = {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "ping"}]}
    r = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hola"
    assert captured["url"] == "https://api.z.ai/api/coding/paas/v4/chat/completions"
    assert captured["auth"] == "Bearer sk-zai-test"
    assert captured["payload"]["messages"][0]["content"] == "ping"


def test_passthrough_stream(api_registry, monkeypatch):
    sse = b'data: {"choices":[{"delta":{"content":"h"}}]}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    real_client = httpx.AsyncClient

    def factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), timeout=kwargs.get("timeout"))

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    client = TestClient(main.app)
    body = {"model": "glm-5.3-flash", "stream": True,
            "messages": [{"role": "user", "content": "ping"}]}
    r = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers.get("content-type", "")
    assert "data: [DONE]" in r.text


def test_upstream_error_passthrough(api_registry, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "quota exceeded", "code": 429}})

    real_client = httpx.AsyncClient

    def factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), timeout=kwargs.get("timeout"))

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    client = TestClient(main.app)
    body = {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "ping"}]}
    r = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 429
    assert "quota exceeded" in r.text


def test_unknown_model_mentions_api_models(api_registry):
    client = TestClient(main.app)
    r = client.post("/v1/chat/completions",
                    json={"model": "nope", "messages": [{"role": "user", "content": "x"}]},
                    headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 404
    assert "glm-5.3-flash" in r.json()["detail"]
