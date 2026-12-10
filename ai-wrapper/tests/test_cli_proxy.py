import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import main  # noqa: E402
from main import _format_cli_prompt, _parse_cli_tool_calls  # noqa: E402

TOOLS = [{
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
}]

def test_prompt_includes_tools_and_tool_history():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "crea el archivo"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
    ]
    prompt = _format_cli_prompt(messages, TOOLS)
    assert "[Available Tools]" in prompt and "- terminal:" in prompt
    assert '[Assistant Tool Call id=call_1]: {"tool_calls": [{"name": "terminal", "arguments": {"command": "ls"}}]}' in prompt
    assert "[Tool Result id=call_1]: a.txt" in prompt


def test_parse_tool_call_plain_and_fenced():
    for text in ('{"tool_calls":[{"name":"terminal","arguments":{"command":"ls"}}]}',
                 '```json\n{"tool_calls":[{"name":"terminal","arguments":"{\\"command\\": \\"ls\\"}"}]}\n```'):
        calls = _parse_cli_tool_calls(text, TOOLS)
        assert calls and calls[0]["function"]["name"] == "terminal"
        assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls"}
        assert calls[0]["id"].startswith("call_")


def test_parse_rejects_text_unknown_tools_and_no_tools():
    assert _parse_cli_tool_calls("HECHO", TOOLS) is None
    assert _parse_cli_tool_calls('{"tool_calls":[{"name":"rm_rf","arguments":{}}]}', TOOLS) is None
    assert _parse_cli_tool_calls('{"tool_calls":[{"name":"terminal","arguments":{}}]}', None) is None


def test_parse_call_syntax_for_known_tool_only():
    calls = _parse_cli_tool_calls('terminal({"command": "cat /tmp/x"})', TOOLS)
    assert calls and json.loads(calls[0]["function"]["arguments"]) == {"command": "cat /tmp/x"}
    assert _parse_cli_tool_calls('rm_rf({"path": "/"})', TOOLS) is None


def test_build_cli_prompt_native_images_avoids_temp_files():
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "que ves?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]
    prompt, temp_files, _files, images = main._build_cli_prompt(msgs, native_images=True)
    assert temp_files == []
    assert images == [{"data": "AAAA", "mimeType": "image/png"}]
    assert "que ves?" in prompt


def test_stream_cli_completion_streams_plain_text_early_even_with_tools(monkeypatch):
    import asyncio

    async def fake_exec(model_id, entry, prompt, effort, on_text=None, files=None, images=None):
        assert on_text is not None
        await on_text("Hola ")
        await on_text("mundo")
        return "Hola mundo", []

    monkeypatch.setattr(main, "_exec_cli", fake_exec)

    class DummyRequest:
        async def is_disconnected(self):
            return False

    async def collect():
        chunks = []
        async for raw in main._stream_cli_completion("gemini-4-hydrogen", {"provider": "agy"}, "hi", DummyRequest(), tools=TOOLS):
            chunks.append(raw.decode() if isinstance(raw, bytes) else raw)
        return chunks

    chunks = asyncio.run(collect())
    joined = "".join(chunks)
    assert '"content": "Hola "' in joined
    assert '"content": "mundo"' in joined
    assert "data: [DONE]" in joined


def test_stream_cli_completion_buffers_and_emits_tool_calls(monkeypatch):
    import asyncio

    async def fake_exec(model_id, entry, prompt, effort, on_text=None, files=None, images=None):
        await on_text('{"tool_calls":[{"name":"terminal",')
        await on_text('"arguments":{"command":"ls"}}]}')
        return '{"tool_calls":[{"name":"terminal","arguments":{"command":"ls"}}]}', []

    monkeypatch.setattr(main, "_exec_cli", fake_exec)

    class DummyRequest:
        async def is_disconnected(self):
            return False

    async def collect():
        chunks = []
        async for raw in main._stream_cli_completion("gemini-4-hydrogen", {"provider": "agy"}, "hi", DummyRequest(), tools=TOOLS):
            chunks.append(raw.decode() if isinstance(raw, bytes) else raw)
        return chunks

    joined = "".join(asyncio.run(collect()))
    assert '"tool_calls"' in joined
    assert '"finish_reason": "tool_calls"' in joined
    assert '"content": "{\\"tool_calls' not in joined
