"""Per-model `stop` sequences declared in config.toml [args]."""
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    main._registry = {}
    main._registry_sig = {}
    main.active_alias = None
    main._swapping = False
    main._inflight = 0
    monkeypatch.setattr(main, "API_KEY", "")


def _write_model(models_dir: Path, alias: str, args_toml: str) -> None:
    m_dir = models_dir / alias
    m_dir.mkdir(parents=True)
    (m_dir / "config.toml").write_text(
        f'[model]\nalias = "{alias}"\nengine = "llama-cuda"\nfile = "m.gguf"\n'
        f"[args]\n{args_toml}"
    )
    (m_dir / "m.gguf").write_bytes(b"gguf")


def _post_chat(monkeypatch, models_dir: Path, payload: dict) -> dict:
    monkeypatch.setattr(main, "MODELS_DIR", models_dir)
    monkeypatch.setattr(main, "acquire_engine", AsyncMock())
    monkeypatch.setattr(main, "release_engine", AsyncMock())
    captured: dict = {}

    class FakeResp:
        status_code = 200
        content = b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def post(self, url, json=None):
            captured.update(json or {})
            return FakeResp()

    with patch.object(main.httpx, "AsyncClient", FakeClient):
        resp = TestClient(main.app).post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    return captured


MSGS = [{"role": "user", "content": "hi"}]


def test_model_stop_merged_with_defaults(monkeypatch, tmp_path):
    _write_model(tmp_path, "violet", 'stop = ["</s>", "<|im_start|>"]\n')
    body = _post_chat(monkeypatch, tmp_path, {"model": "violet", "messages": MSGS})
    assert body["stop"] == ["<|im_end|>", "<|endoftext|>", "</s>", "<|im_start|>"]


def test_model_stop_merged_with_client_list_without_duplicates(monkeypatch, tmp_path):
    _write_model(tmp_path, "violet", 'stop = ["</s>", "<|im_end|>"]\n')
    body = _post_chat(monkeypatch, tmp_path,
                      {"model": "violet", "messages": MSGS, "stop": ["END"]})
    assert body["stop"] == ["END", "<|im_end|>", "</s>"]


def test_model_stop_merged_with_client_string(monkeypatch, tmp_path):
    _write_model(tmp_path, "violet", 'stop = ["</s>"]\n')
    body = _post_chat(monkeypatch, tmp_path,
                      {"model": "violet", "messages": MSGS, "stop": "END"})
    assert body["stop"] == ["END", "<|im_end|>", "</s>"]


def test_model_without_stop_keeps_previous_behavior(monkeypatch, tmp_path):
    _write_model(tmp_path, "plain", "ctx_size = 4096\n")
    body = _post_chat(monkeypatch, tmp_path, {"model": "plain", "messages": MSGS})
    assert body["stop"] == ["<|im_end|>", "<|endoftext|>"]
    main._registry, main._registry_sig = {}, {}
    body = _post_chat(monkeypatch, tmp_path,
                      {"model": "plain", "messages": MSGS, "stop": "END"})
    assert body["stop"] == ["END", "<|im_end|>"]


def test_stop_is_not_passed_to_llama_server(monkeypatch, tmp_path):
    _write_model(tmp_path, "violet", 'stop = ["</s>"]\n')
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)
    cmd = main.build_engine_command(main.scan_registry()["violet"])
    assert "</s>" not in cmd
    assert not any("stop" in str(x) for x in cmd)


@pytest.mark.parametrize("bad", ['stop = "</s>"\n', 'stop = ["</s>", 3]\n', 'stop = [""]\n'])
def test_invalid_stop_excludes_model(monkeypatch, tmp_path, bad):
    _write_model(tmp_path, "broken", bad)
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path)
    assert "broken" not in main.scan_registry()
