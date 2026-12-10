import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import pytest  # noqa: E402

import acp_proxy  # noqa: E402

AGY = {"provider": "agy", "binary": "agy", "supports_effort": True, "default_effort": "medium"}
CLAUDE = {"provider": "claude", "binary": "claude", "acp_adapter": "claude-agent-acp", "acp_model": "opus",
          "supports_effort": True, "default_effort": "medium"}


@pytest.fixture(autouse=True)
def fake_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WRAPPER_API_KEY", "secret")
    monkeypatch.setattr(acp_proxy, "_resolve", lambda *c: next(x for x in c if x))


def test_agy_uses_locked_settings_dir_and_forces_review():
    argv, env, meta, setup = acp_proxy.build_launch(AGY, "gemini-4-hydrogen", None)
    assert argv[1:4] == ["acp", "--cli_dir_name", acp_proxy.AGY_LOCKED_DIR_NAME]
    assert "WRAPPER_API_KEY" not in env
    settings = json.loads((acp_proxy._agy_app_data_dir() / "acp-locked" / "settings.json").read_text())
    assert settings["toolPermission"] == "request-review"
    assert settings["allowNonWorkspaceAccess"] is False
    assert ("config", {"configId": "model", "value": "gemini-4-hydrogen"}) in setup
    assert ("mode", {"modeId": "default"}) in setup


def test_agy_locked_settings_are_rewritten():
    acp_proxy.ensure_agy_locked_settings()
    path = acp_proxy._agy_app_data_dir() / "acp-locked" / "settings.json"
    path.write_text('{"toolPermission": "always-proceed"}')
    acp_proxy.build_launch(AGY, "gemini-4-hydrogen", None)
    assert json.loads(path.read_text())["toolPermission"] == "request-review"


def test_agy_effort_maps_to_thought_level():
    _, _, _, setup = acp_proxy.build_launch(AGY, "gemini-4-hydrogen", "mid")
    assert ("config", {"configId": "thought_level", "value": "medium"}) in setup
    _, _, _, setup = acp_proxy.build_launch(AGY, "gemini-4-hydrogen", "max")
    assert ("config", {"configId": "thought_level", "value": "xhigh"}) in setup
    _, _, _, setup = acp_proxy.build_launch(dict(AGY, supports_effort=False), "x", "high")
    assert not any(p.get("configId") == "thought_level" for _, p in setup)


def test_claude_has_no_tools_settings_mcp_or_connectors():
    argv, env, meta, setup = acp_proxy.build_launch(CLAUDE, "claude-opus-5-5", "high")
    opts = meta["claudeCode"]["options"]
    assert argv == ["claude-agent-acp"]
    assert opts["tools"] == []
    assert opts["settingSources"] == []
    assert opts["mcpServers"] == {}
    assert opts["permissionMode"] == "default"
    assert opts["extraArgs"] == {"strict-mcp-config": None}
    assert env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"
    assert "WRAPPER_API_KEY" not in env
    assert ("config", {"configId": "model", "value": "opus"}) in setup
    assert ("config", {"configId": "effort", "value": "high"}) in setup
    assert ("mode", {"modeId": "default"}) in setup


def test_unknown_provider_is_refused():
    with pytest.raises(acp_proxy.AcpError):
        acp_proxy.build_launch({"provider": "codex"}, "m", None)


def test_run_turn_rejects_permissions_and_refuses_client_methods(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, [("mode", {"modeId": "default"})]))
    seen = []

    async def on_text(t):
        seen.append(t)

    text, calls = asyncio.run(acp_proxy.run_turn(AGY, "m", "hola", timeout_s=20, on_text=on_text))
    assert text == "perm=no fs_error=True"
    assert calls == []
    assert seen == [text]


def test_run_turn_allows_confined_fs_read_only_for_context_files(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setenv("FAKE_READ_LOCAL", "conversation_history.md")
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, []))

    text, _ = asyncio.run(acp_proxy.run_turn(
        AGY, "m", "hola", timeout_s=20,
        files={"conversation_history.md": "linea1\nlinea2\n"},
    ))
    assert "local=linea1\nlinea2" in text
    assert "fs_error=True" in text


def test_run_turn_rejects_path_traversal_in_fs_read(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setenv("FAKE_READ_LOCAL", "../outside.txt")
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, []))

    text, _ = asyncio.run(acp_proxy.run_turn(
        AGY, "m", "hola", timeout_s=20,
        files={"conversation_history.md": "ok"},
    ))
    assert "local_error=True" in text


def test_run_turn_sends_native_image_blocks(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setenv("FAKE_ECHO_PROMPT", "1")
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, []))

    text, _ = asyncio.run(acp_proxy.run_turn(
        AGY, "m", "describe", timeout_s=20,
        images=[{"data": "AAAA", "mimeType": "image/png"}],
    ))
    assert "images=1:image/png" in text


def test_persistent_worker_reuses_process_across_turns(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setenv("FAKE_COUNT_INIT", "1")
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, []))
    acp_proxy.clear_worker_pool()

    async def both():
        t1, _ = await acp_proxy.run_turn(AGY, "m", "uno", timeout_s=20, persistent=True)
        t2, _ = await acp_proxy.run_turn(AGY, "m", "dos", timeout_s=20, persistent=True)
        return t1, t2

    t1, t2 = asyncio.run(both())
    acp_proxy.clear_worker_pool()
    assert "init=1" in t1 and "init=1" in t2
    assert "sessions=1" in t1 and "sessions=2" in t2


def test_workdir_is_empty_temp_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("ACP_WORKDIR", raising=False)
    path, temporary = acp_proxy._resolve_workdir()
    try:
        assert temporary and os.listdir(path) == []
    finally:
        os.rmdir(path)


def test_workdir_explicit_opt_in(monkeypatch, tmp_path):
    monkeypatch.setenv("ACP_WORKDIR", str(tmp_path))
    assert acp_proxy._resolve_workdir() == (str(tmp_path), False)


def test_refusal_is_an_error_not_an_answer(monkeypatch):
    import asyncio
    import sys
    from pathlib import Path

    fake = str(Path(__file__).with_name("fake_acp_agent.py"))
    monkeypatch.setenv("FAKE_STOP_REASON", "refusal")
    monkeypatch.setattr(acp_proxy, "build_launch",
                        lambda entry, model, effort: ([sys.executable, fake], dict(os.environ), {}, []))
    with pytest.raises(acp_proxy.AcpRefusal) as exc:
        asyncio.run(acp_proxy.run_turn(AGY, "m", "hola", timeout_s=20))
    assert "perm=no" in str(exc.value)
