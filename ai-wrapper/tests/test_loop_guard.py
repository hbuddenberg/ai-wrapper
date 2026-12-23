import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["WRAPPER_API_KEY"] = "test-key"  # main reads it at import time

import main  # noqa: E402

N = main.LOOP_GUARD_THRESHOLD


def _assistant_call(name: str, args: str):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}
        ],
    }


def _tool_result(text: str = "ok"):
    return {"role": "tool", "tool_call_id": "call_1", "content": text}


def test_detect_tool_loop_triggers_on_threshold_identical_turns():
    msgs = [
        {"role": "user", "content": "check status"},
        _assistant_call("bash", '{"command":"ls"}'),
        _tool_result("err"),
    ]
    for _ in range(N - 1):
        msgs += [_assistant_call("bash", '{"command": "ls"}'), _tool_result("err")]
    assert main._detect_tool_loop(msgs) == "bash"


def test_detect_tool_loop_ignores_fewer_than_threshold():
    msgs = [
        {"role": "user", "content": "check status"},
    ]
    for _ in range(N - 1):
        msgs += [_assistant_call("bash", '{"command": "ls"}'), _tool_result("err")]
    assert main._detect_tool_loop(msgs) is None


def test_detect_tool_loop_ignores_different_arguments():
    msgs = [
        {"role": "user", "content": "read files"},
        _assistant_call("read", '{"path": "a.py"}'),
        _tool_result("a"),
        _assistant_call("read", '{"path": "b.py"}'),
        _tool_result("b"),
        _assistant_call("read", '{"path": "c.py"}'),
        _tool_result("c"),
    ]
    assert main._detect_tool_loop(msgs) is None


def test_detect_tool_loop_resets_on_user_message():
    msgs = [
        {"role": "user", "content": "try 1"},
        _assistant_call("bash", '{"command": "ls"}'),
        _tool_result("err"),
        _assistant_call("bash", '{"command": "ls"}'),
        _tool_result("err"),
        {"role": "user", "content": "try again"},
        _assistant_call("bash", '{"command": "ls"}'),
        _tool_result("err"),
    ]
    assert main._detect_tool_loop(msgs) is None


def test_apply_tool_loop_guard_strips_tools_and_adds_note():
    body = {
        "model": "qwen3.5-9b-abliterated",
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "messages": [
            {"role": "user", "content": "go"},
            *[x for _ in range(N) for x in (_assistant_call("bash", '{"command": "pwd"}'), _tool_result("same"))],
        ],
    }
    hit = main._apply_tool_loop_guard(body)
    assert hit == "bash"
    assert "tools" not in body
    assert "tool_choice" not in body
    assert "parallel_tool_calls" not in body
    assert any(
        m.get("role") == "user" and "[Loop guard]" in str(m.get("content", ""))
        for m in body["messages"]
    )


def test_detect_tool_loop_canonicalizes_key_order_and_dict_args():
    u = {"role": "user", "content": "go"}
    msgs = [
        u,
        _assistant_call("f", '{"a":1,"b":2}'),
        _tool_result(),
        _assistant_call("f", '{ "b" : 2,  "a":1}'),
        _tool_result(),
        _assistant_call("f", {"b": 2, "a": 1}),
        _tool_result(),
    ]
    for _ in range(N - 3):
        msgs += [_assistant_call("f", '{"a": 1, "b": 2}'), _tool_result()]
    assert main._detect_tool_loop(msgs) == "f"


def test_detect_tool_loop_plain_assistant_turn_breaks_streak():
    msgs = [
        {"role": "user", "content": "go"},
        _assistant_call("f", "{}"),
        _tool_result(),
        {"role": "assistant", "content": "hi"},
    ]
    for _ in range(N - 1):
        msgs += [_assistant_call("f", "{}"), _tool_result()]
    assert main._detect_tool_loop(msgs) is None


def test_detect_tool_loop_handles_empty_and_non_list():
    assert main._detect_tool_loop([]) is None
    assert main._detect_tool_loop(None) is None


def test_apply_tool_loop_guard_leaves_body_untouched_without_loop():
    loop = [{"role": "user", "content": "go"}] + [
        x for _ in range(N) for x in (_assistant_call("f", "{}"), _tool_result())
    ]
    cases = [
        {"tools": [1], "tool_choice": "auto", "parallel_tool_calls": True, "messages": loop[:3]},
        {"messages": copy.deepcopy(loop)},
        {"tools": [1], "tool_choice": "none", "messages": copy.deepcopy(loop)},
        {"tools": [1]},
    ]
    for body in cases:
        before = json.dumps(body, sort_keys=True)
        assert main._apply_tool_loop_guard(body) is None
        assert json.dumps(body, sort_keys=True) == before


def test_loop_guard_note_is_user_role_and_resets_streak():
    body = {
        "tools": [1],
        "tool_choice": "required",
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "go"}]
        + [x for _ in range(N) for x in (_assistant_call("f", "{}"), _tool_result())],
    }
    assert main._apply_tool_loop_guard(body) == "f"
    assert sorted(body) == ["messages", "temperature"]
    assert body["messages"][-1]["role"] == "user"
    assert not any(m.get("role") == "system" for m in body["messages"])
    assert main._detect_tool_loop(body["messages"]) is None


def test_detect_tool_loop_skips_system_and_non_dict_entries():
    u = {"role": "user", "content": "go"}
    msgs = [u, "junk"] + [
        x
        for _ in range(N)
        for x in (_assistant_call("f", "{bad"), {"role": "system", "content": "s"}, _tool_result())
    ]
    assert main._detect_tool_loop(msgs) == "f"


# ---- identical plain-text replies (limit = N = 6) -------------------------

def _text_loop(n, text="Lo siento, no puedo ayudar con eso."):
    msgs = []
    for i in range(n):
        msgs += [{"role": "user", "content": f"insisto {i}"}, {"role": "assistant", "content": text}]
    msgs.append({"role": "user", "content": "otra vez"})
    return msgs


def test_threshold_is_six():
    assert main.LOOP_GUARD_THRESHOLD == 6


def test_detect_text_loop_triggers_at_six_identical_replies_across_user_turns():
    assert main._detect_text_loop(_text_loop(6)) is True


def test_detect_text_loop_ignores_five_identical_replies():
    assert main._detect_text_loop(_text_loop(5)) is False


def test_detect_text_loop_requires_the_latest_replies_to_match():
    msgs = _text_loop(6)
    msgs.insert(-1, {"role": "assistant", "content": "Respuesta distinta"})
    assert main._detect_text_loop(msgs) is False


def test_detect_text_loop_normalizes_whitespace_and_content_parts():
    msgs = []
    for i in range(6):
        content = [{"type": "text", "text": "Hola   mundo\n"}] if i % 2 else "  Hola mundo "
        msgs += [{"role": "user", "content": "x"}, {"role": "assistant", "content": content}]
    assert main._detect_text_loop(msgs) is True


def test_detect_text_loop_ignores_empty_replies_and_tool_call_turns():
    empty = [x for _ in range(6) for x in ({"role": "user", "content": "x"}, {"role": "assistant", "content": ""})]
    assert main._detect_text_loop(empty) is False
    msgs = _text_loop(6)
    msgs.insert(-1, _assistant_call("f", "{}"))
    assert main._detect_text_loop(msgs) is False


def test_detect_text_loop_handles_empty_and_non_list():
    assert main._detect_text_loop([]) is False
    assert main._detect_text_loop(None) is False
    assert main._detect_text_loop(["junk", 3]) is False


def test_apply_text_loop_guard_adds_note_and_raises_penalties():
    body = {"model": "m", "messages": _text_loop(6)}
    n_before = len(body["messages"])
    assert main._apply_text_loop_guard(body) is True
    assert len(body["messages"]) == n_before + 1
    note = body["messages"][-1]
    assert note["role"] == "user" and "[Loop guard]" in note["content"]
    assert body["repeat_penalty"] >= 1.1
    assert body["presence_penalty"] >= 0.5
    # a fresh, different reply ends the streak on the next request
    body["messages"] += [{"role": "assistant", "content": "Otra respuesta"}, {"role": "user", "content": "ok"}]
    assert main._detect_text_loop(body["messages"]) is False


def test_apply_text_loop_guard_never_lowers_client_penalties_and_keeps_tools():
    body = {
        "tools": [1],
        "repeat_penalty": 1.3,
        "presence_penalty": 1.5,
        "messages": _text_loop(6),
    }
    assert main._apply_text_loop_guard(body) is True
    assert body["repeat_penalty"] == 1.3
    assert body["presence_penalty"] == 1.5
    assert body["tools"] == [1]


def test_apply_text_loop_guard_leaves_body_untouched_without_loop():
    for body in ({"messages": _text_loop(5)}, {"messages": []}, {}):
        before = json.dumps(body, sort_keys=True)
        assert main._apply_text_loop_guard(body) is False
        assert json.dumps(body, sort_keys=True) == before
