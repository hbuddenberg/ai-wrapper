import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


@pytest.fixture(autouse=True)
def reset_state(monkeypatch, tmp_path):
    main._registry = {}
    main._registry_sig = {}
    main.active_alias = None
    main._swapping = False
    main._inflight = 0
    monkeypatch.setattr(main, "API_KEY", "")


def test_no_jinja_model_reports_no_tools_and_strips_tools_on_chat(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    m_dir = models_dir / "mn-violet"
    m_dir.mkdir(parents=True)
    (m_dir / "config.toml").write_text(
        '[model]\nalias = "mn-violet"\nengine = "llama-cuda"\nfile = "model.gguf"\n'
        '[args]\nextra = ["--no-jinja", "--chat-template", "mistral-v3-tekken"]\n'
    )
    (m_dir / "model.gguf").write_bytes(b"gguf")
    monkeypatch.setattr(main, "MODELS_DIR", models_dir)

    client = TestClient(main.app)
    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    by_id = {m["id"]: m for m in models_resp.json()["data"]}
    assert by_id["mn-violet"]["supports_tools"] is False
    assert by_id["mn-violet"]["capabilities"]["tools"] is False

    monkeypatch.setattr(main, "acquire_engine", AsyncMock())
    monkeypatch.setattr(main, "release_engine", AsyncMock())

    captured_json = {}

    class FakeResp:
        status_code = 200
        content = b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json=None):
            captured_json.update(json or {})
            return FakeResp()

    with patch.object(main.httpx, "AsyncClient", FakeClient):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mn-violet",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "foo"}}],
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            },
        )

    assert resp.status_code == 200
    assert "tools" not in captured_json
    assert "tool_choice" not in captured_json
    assert "parallel_tool_calls" not in captured_json


def test_normalize_messages_maps_developer_role_to_system():
    msgs = [
        {"role": "developer", "content": "Follow rules strictly."},
        {"role": "user", "content": "Hi"},
    ]
    out = main._normalize_messages(msgs)
    assert out[0]["role"] == "system"
    assert out[0]["content"] == "Follow rules strictly."
    cli_prompt = main._format_cli_prompt(msgs)
    assert cli_prompt.startswith("[System Instructions]\nFollow rules strictly.\n\n")


def test_normalize_messages_merges_multiple_system_messages():
    msgs = [
        {"role": "system", "content": "Rule 1"},
        {"role": "developer", "content": "Rule 2"},
        {"role": "user", "content": "Hi"},
    ]
    out = main._normalize_messages(msgs)
    assert len(out) == 2
    assert out[0] == {"role": "system", "content": "Rule 1\n\nRule 2"}


def test_scan_registry_excludes_missing_gguf_file(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    ghost_dir = models_dir / "ghost-model"
    ghost_dir.mkdir(parents=True)
    (ghost_dir / "config.toml").write_text(
        '[model]\nalias = "ghost-model"\nengine = "llama-cuda"\nfile = "missing.gguf"\n'
    )
    monkeypatch.setattr(main, "MODELS_DIR", models_dir)
    reg = main.scan_registry()
    assert "ghost-model" not in reg


def test_per_model_capability_flags_and_cli_leak_guard(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    m_dir = models_dir / "lotus-test"
    m_dir.mkdir(parents=True)
    (m_dir / "config.toml").write_text(
        '[model]\nalias = "lotus-test"\nengine = "llama-cuda"\nfile = "m.gguf"\n'
        '[args]\nsupports_reasoning = false\nsupports_reasoning_effort = false\nsupports_tools = false\n'
    )
    (m_dir / "m.gguf").write_bytes(b"gguf")
    monkeypatch.setattr(main, "MODELS_DIR", models_dir)

    client = TestClient(main.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    m = [x for x in resp.json()["data"] if x["id"] == "lotus-test"][0]
    assert m["supports_reasoning"] is False
    assert m["supports_reasoning_effort"] is False
    assert m["supports_tools"] is False

    cmd = main.build_engine_command(main.scan_registry()["lotus-test"])
    assert "--supports_reasoning" not in cmd
    assert "--supports_reasoning_effort" not in cmd
    assert "--supports_tools" not in cmd
