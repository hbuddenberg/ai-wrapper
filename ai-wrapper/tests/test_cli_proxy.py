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
