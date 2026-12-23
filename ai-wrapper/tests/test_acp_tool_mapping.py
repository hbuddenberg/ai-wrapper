import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["WRAPPER_API_KEY"] = "test-key"  # main reads it at import time

import main  # noqa: E402


def _tool(name, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in props}},
        },
    }


PI_TOOLS = [
    _tool("bash", command=1, timeout=1),
    _tool("read", path=1),
    _tool("write", path=1, content=1),
]
HERMES_TOOLS = [_tool("terminal", command=1), _tool("file", action=1, path=1, content=1)]

CMD = {"name": "terminal", "arguments": {"command": "ls -la"}}
READ = {"name": "file", "arguments": {"action": "read", "path": "/tmp/a.txt"}}
WRITE = {"name": "file", "arguments": {"action": "write", "path": "/tmp/a.txt", "content": "hi"}}


def test_command_maps_to_bash_for_pi():
    out = main._resolve_acp_tool_calls([CMD], PI_TOOLS)
    assert out == [{"name": "bash", "arguments": {"command": "ls -la"}}]


def test_read_and_write_map_to_pi_tools():
    out = main._resolve_acp_tool_calls([READ, WRITE], PI_TOOLS)
    assert out == [
        {"name": "read", "arguments": {"path": "/tmp/a.txt"}},
        {"name": "write", "arguments": {"path": "/tmp/a.txt", "content": "hi"}},
    ]


def test_hermes_names_pass_through_unchanged():
    out = main._resolve_acp_tool_calls([CMD, READ, WRITE], HERMES_TOOLS)
    assert out == [CMD, READ, WRITE]


def test_argument_key_follows_the_client_schema():
    tools = [_tool("shell", cmd=1)]
    out = main._resolve_acp_tool_calls([CMD], tools)
    assert out == [{"name": "shell", "arguments": {"cmd": "ls -la"}}]


def test_unavailable_tools_are_dropped():
    assert main._resolve_acp_tool_calls([CMD], [_tool("read", path=1)]) == []
    assert main._resolve_acp_tool_calls([READ], [_tool("bash", command=1)]) == []
    assert main._resolve_acp_tool_calls([CMD], None) == []
    assert main._resolve_acp_tool_calls([CMD], []) == []
    assert main._resolve_acp_tool_calls([{"name": "weird", "arguments": {}}], PI_TOOLS) == []


def test_resolution_is_idempotent():
    once = main._resolve_acp_tool_calls([CMD, READ], PI_TOOLS)
    assert main._resolve_acp_tool_calls(once, PI_TOOLS) == once


def test_cli_message_emits_client_tool_names():
    msg, finish = main._cli_message("", PI_TOOLS, [CMD])
    assert finish == "tool_calls"
    call = msg["tool_calls"][0]["function"]
    assert call["name"] == "bash"
    assert json.loads(call["arguments"]) == {"command": "ls -la"}


def test_cli_message_never_calls_a_tool_the_client_lacks():
    msg, finish = main._cli_message("", [_tool("read", path=1)], [CMD])
    assert finish == "stop"
    assert "tool_calls" not in msg
    assert msg["content"].strip()  # explains instead of returning an empty reply


def test_cli_message_keeps_model_text_when_calls_are_dropped():
    msg, finish = main._cli_message("Hecho.", None, [CMD])
    assert (msg, finish) == ({"role": "assistant", "content": "Hecho."}, "stop")
