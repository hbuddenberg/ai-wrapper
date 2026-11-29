import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


@pytest.fixture(autouse=True)
def reset_state(monkeypatch, tmp_path):
    main._cli_registry = {}
    main._cli_registry_mtime = None
    main._cli_semaphores.clear()
    main._registry = {}
    main._registry_sig = {}
    monkeypatch.setattr(main, "API_KEY", "")
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path / "empty_models")
    (tmp_path / "empty_models").mkdir()


def test_cli_providers_catalog_loads_all_models():
    """S1: cli_providers.toml exposes all 10 agy models and 3 claude models with exact context_length."""
    reg = main.scan_cli_registry()
    expected_agy = {
        "gemini-4-hydrogen-high": 1048576,
        "gemini-4-hydrogen-xhigh": 1048576,
        "gemini-4-hydrogen-medium": 1048576,
        "gemini-4-hydrogen-low": 1048576,
        "gemini-3.8-flash-high": 1048576,
        "gemini-3.8-flash-medium": 1048576,
        "gemini-3.8-flash-low": 1048576,
        "claude-sonnet-4-6": 200000,
        "claude-opus-4-6-thinking": 200000,
        "gpt-oss-120b-medium": 131072,
    }
    expected_claude = {
        "claude-3-7-sonnet": 200000,
        "claude-3-5-sonnet": 200000,
        "claude-3-5-haiku": 200000,
    }
    for model_id, ctx in expected_agy.items():
        assert model_id in reg
        assert reg[model_id]["provider"] == "agy"
        assert reg[model_id]["context_length"] == ctx
    for model_id, ctx in expected_claude.items():
        assert model_id in reg
        assert reg[model_id]["provider"] == "claude"
        assert reg[model_id]["context_length"] == ctx


def test_v1_models_includes_cli_and_gguf_models(monkeypatch, tmp_path):
    """S1: /v1/models lists both GGUF local models and CLI-backed models."""
    models_dir = tmp_path / "models"
    gemma_dir = models_dir / "gemma-test"
    gemma_dir.mkdir(parents=True)
    (gemma_dir / "config.toml").write_text(
        '[model]\nalias = "gemma-test"\nengine = "llama-cuda"\nfile = "gemma.gguf"\n'
        '[args]\nctx_size = 65536\ndefault_max_tokens = 4096\n'
    )
    (gemma_dir / "gemma.gguf").write_bytes(b"gguf")
    monkeypatch.setattr(main, "MODELS_DIR", models_dir)

    client = TestClient(main.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    by_id = {m["id"]: m for m in data["data"]}
    assert "gemma-test" in by_id
    assert by_id["gemma-test"]["owned_by"] == "llama-cuda"
    assert by_id["gemma-test"]["context_length"] == 65536
    assert by_id["gemma-test"]["max_tokens"] == 4096
    assert by_id["gemma-test"]["max_output_tokens"] == 4096
    assert by_id["gemma-test"]["limit"] == {"context": 65536, "output": 4096}
    assert "gemini-4-hydrogen-high" in by_id
    assert by_id["gemini-4-hydrogen-high"]["owned_by"] == "agy"
    assert by_id["gemini-4-hydrogen-high"]["context_length"] == 1048576
    assert by_id["gemini-4-hydrogen-high"]["max_output_tokens"] > 0
    assert by_id["gemini-4-hydrogen-high"]["limit"]["context"] == 1048576
    assert by_id["gemini-4-hydrogen-high"]["limit"]["output"] == by_id["gemini-4-hydrogen-high"]["max_output_tokens"]
    assert by_id["gemini-4-hydrogen-high"]["supports_vision"] is True
    assert by_id["gemini-4-hydrogen-high"]["modalities"] == ["text", "image"]
    assert by_id["gemini-4-hydrogen-high"]["supports_tools"] is True
    assert by_id["gemini-4-hydrogen-high"]["supports_reasoning"] is True
    assert by_id["gemini-4-hydrogen-high"]["supports_reasoning_effort"] is True
    assert "claude-3-7-sonnet" in by_id
    assert by_id["claude-3-7-sonnet"]["owned_by"] == "claude"
    assert by_id["claude-3-7-sonnet"]["context_length"] == 200000


def test_format_cli_prompt_system_and_multiturn():
    """S2: system message prepended with [System Instructions], turns formatted as [User]: / [Assistant]:."""
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": [{"type": "text", "text": "How are you?"}]},
    ]
    prompt = main._format_cli_prompt(messages)
    assert prompt.startswith("[System Instructions]\nBe concise.\n\n")
    assert "[User]: Hello" in prompt
    assert "[Assistant]: Hi there!" in prompt
    assert "[User]: How are you?" in prompt


def test_build_cli_command_short_and_long(monkeypatch):
    """S3: agy/claude flags for short prompts vs stdin + --input-format text for >4000 chars."""
    monkeypatch.setattr(main, "_resolve_cli_binary", lambda cfg: f"/usr/local/bin/{cfg['provider']}")

    agy_cfg = {"provider": "agy", "binary": "/var/home/hbuddenberg/.local/bin/agy", "fallback_binary": "agy"}
    cmd_short, stdin_short = main._build_cli_command(agy_cfg, "gemini-4-hydrogen-high", "hello")
    assert cmd_short == [
        "/usr/local/bin/agy",
        "-p", "hello",
        "--model", "gemini-4-hydrogen-high",
        "--dangerously-skip-permissions",
        "--print-timeout", "300s",
    ]
    assert stdin_short is None

    long_prompt = "x" * 4001
    cmd_long, stdin_long = main._build_cli_command(agy_cfg, "gemini-4-hydrogen-high", long_prompt)
    assert cmd_long == [
        "/usr/local/bin/agy",
        "-p",
        "--input-format", "text",
        "--model", "gemini-4-hydrogen-high",
        "--dangerously-skip-permissions",
        "--print-timeout", "300s",
    ]
    assert stdin_long == long_prompt.encode("utf-8")

    claude_cfg = {"provider": "claude", "binary": "/var/home/hbuddenberg/.local/bin/claude", "fallback_binary": "claude"}
    cmd_claude, stdin_claude = main._build_cli_command(claude_cfg, "claude-3-7-sonnet", "hi")
    assert cmd_claude == [
        "/usr/local/bin/claude",
        "-p", "hi",
        "--model", "claude-3-7-sonnet",
        "--dangerously-skip-permissions",
    ]
    assert stdin_claude is None


def test_chat_completions_cli_non_streaming(monkeypatch):
    """S3/S4: non-streaming CLI model returns standard OpenAI JSON and does NOT acquire GPU engine."""
    monkeypatch.setattr(main, "_resolve_cli_binary", lambda cfg: f"/usr/local/bin/{cfg['provider']}")

    acquire_called = False

    async def fake_acquire(*args, **kwargs):
        nonlocal acquire_called
        acquire_called = True

    monkeypatch.setattr(main, "acquire_engine", fake_acquire)

    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"Hello from Antigravity!", b""))

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=fake_proc)) as mock_exec:
        client = TestClient(main.app)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen-high",
                "messages": [{"role": "user", "content": "Say hi"}],
                "stream": False,
            },
        )

    assert resp.status_code == 200
    assert acquire_called is False
    mock_exec.assert_called_once()
    body = resp.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert body["model"] == "gemini-4-hydrogen-high"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello from Antigravity!"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_chat_completions_cli_streaming(monkeypatch):
    """S4: streaming CLI model emits OpenAI SSE chunks and terminates with [DONE]."""
    monkeypatch.setattr(main, "_resolve_cli_binary", lambda cfg: f"/usr/local/bin/{cfg['provider']}")

    chunks = [b"Hello ", b"world!", b""]

    async def fake_read(_n=1024):
        return chunks.pop(0) if chunks else b""

    fake_stdout = MagicMock()
    fake_stdout.read = fake_read

    fake_stderr = MagicMock()
    fake_stderr.read = AsyncMock(return_value=b"")

    fake_proc = MagicMock()
    fake_proc.stdout = fake_stdout
    fake_proc.stderr = fake_stderr
    fake_proc.returncode = 0
    fake_proc.wait = AsyncMock(return_value=0)

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=fake_proc)):
        client = TestClient(main.app)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "claude-3-7-sonnet",
                "messages": [{"role": "user", "content": "Say hi"}],
                "stream": True,
            },
        )

    assert resp.status_code == 200
    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[6:]) for ln in lines[:-1]]
    content = "".join(p["choices"][0]["delta"].get("content", "") for p in payloads)
    assert content == "Hello world!"
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


def test_chat_completions_cli_nonzero_exit_returns_502(monkeypatch):
    """S3/S4: non-zero CLI exit surfaces 502 with stderr detail."""
    monkeypatch.setattr(main, "_resolve_cli_binary", lambda cfg: f"/usr/local/bin/{cfg['provider']}")

    fake_proc = MagicMock()
    fake_proc.returncode = 1
    fake_proc.communicate = AsyncMock(return_value=(b"", b"OAuth token expired"))

    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=fake_proc)):
        client = TestClient(main.app)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "claude-3-5-haiku",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )

    assert resp.status_code == 502
    assert "OAuth token expired" in resp.json()["detail"]


def test_build_cli_env_sets_is_sandbox_for_claude():
    """S3: claude CLI needs IS_SANDBOX=1 when running as root inside container."""
    claude_env = main._build_cli_env({"provider": "claude"})
    assert claude_env.get("IS_SANDBOX") == "1"
    agy_env = main._build_cli_env({"provider": "agy"})
    assert "IS_SANDBOX" not in agy_env or agy_env.get("IS_SANDBOX") == main.os.environ.get("IS_SANDBOX")


def test_build_cli_command_passes_effort_for_agy_and_claude(monkeypatch):
    """reasoning_effort / reasoning.effort forwards --effort <level> to agy and claude."""
    monkeypatch.setattr(main, "_resolve_cli_binary", lambda cfg: f"/usr/local/bin/{cfg['provider']}")

    agy_cfg = {"provider": "agy", "binary": "agy", "fallback_binary": "agy"}
    cmd_agy, _ = main._build_cli_command(agy_cfg, "gemini-4-hydrogen-high", "hi", effort="high")
    assert "--effort" in cmd_agy
    assert cmd_agy[cmd_agy.index("--effort") + 1] == "high"

    claude_cfg = {"provider": "claude", "binary": "claude", "fallback_binary": "claude"}
    cmd_claude, _ = main._build_cli_command(claude_cfg, "claude-3-7-sonnet", "hi", effort="xhigh")
    assert "--effort" in cmd_claude
    assert cmd_claude[cmd_claude.index("--effort") + 1] == "xhigh"

    assert main._extract_cli_effort({"reasoning_effort": "medium"}) == "medium"
    assert main._extract_cli_effort({"reasoning": {"effort": "max"}}) == "max"
    assert main._extract_cli_effort({"reasoning_effort": "minimal"}) == "low"
    assert main._extract_cli_effort({"reasoning_effort": "invalid"}) is None


def test_cli_providers_per_model_capability_overrides(monkeypatch, tmp_path):
    cfg = tmp_path / "cli_providers.toml"
    cfg.write_text(
        '[providers.agy]\nbinary = "agy"\n[providers.agy.models]\n'
        '"m-custom" = { context_length = 32000, supports_reasoning = false, supports_reasoning_effort = false, supports_tools = false }\n'
    )
    monkeypatch.setattr(main, "CLI_PROVIDERS_FILE", cfg)
    reg = main.scan_cli_registry()
    assert reg["m-custom"]["supports_reasoning"] is False
    assert reg["m-custom"]["supports_reasoning_effort"] is False
    assert reg["m-custom"]["supports_tools"] is False


def test_format_cli_prompt_with_base64_image_creates_and_cleans_temp_file():
    import base64
    png_1x1 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_1x1}"}},
            ],
        }
    ]
    prompt, temp_files = main._format_cli_prompt_with_images(messages)
    try:
        assert len(temp_files) == 1
        assert temp_files[0].exists()
        assert temp_files[0].suffix == ".png"
        assert str(temp_files[0]) in prompt
        assert "What is in this image?" in prompt
    finally:
        for p in temp_files:
            p.unlink(missing_ok=True)
