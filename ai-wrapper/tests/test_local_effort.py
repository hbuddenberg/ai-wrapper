import os

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import main  # noqa: E402
from main import _apply_local_effort  # noqa: E402


def test_default_is_medium_budget():
    body = {"max_tokens": 4096}
    _apply_local_effort(body, client_set_limit=False)
    assert body["thinking_budget_tokens"] == 2048
    assert body["reasoning_effort"] == "medium"
    assert body["max_tokens"] == 4096


def test_mid_alias_and_effort_key_are_normalized():
    body = {"effort": "mid"}
    _apply_local_effort(body, client_set_limit=True)
    assert "effort" not in body
    assert body["reasoning_effort"] == "medium"
    assert body["thinking_budget_tokens"] == 2048


def test_none_disables_thinking_and_drops_effort():
    body = {"reasoning_effort": "none"}
    _apply_local_effort(body, client_set_limit=True)
    assert body["thinking_budget_tokens"] == 0
    assert "reasoning_effort" not in body


def test_high_widens_injected_max_tokens():
    body = {"reasoning_effort": "high", "max_tokens": 4096}
    _apply_local_effort(body, client_set_limit=False)
    assert body["thinking_budget_tokens"] == 8192
    assert body["max_tokens"] == 8192 + main.ANSWER_HEADROOM_TOKENS


def test_high_keeps_client_max_tokens():
    body = {"reasoning_effort": "high", "max_tokens": 1000}
    _apply_local_effort(body, client_set_limit=True)
    assert body["max_tokens"] == 1000


def test_max_is_unlimited():
    body = {"reasoning_effort": "max", "max_tokens": 4096}
    _apply_local_effort(body, client_set_limit=False)
    assert "thinking_budget_tokens" not in body
    assert "reasoning_effort" not in body
    assert body["max_tokens"] == main.UNLIMITED_THINKING_MAX_TOKENS


def test_explicit_budget_wins():
    body = {"reasoning_effort": "low", "thinking_budget_tokens": 77}
    _apply_local_effort(body, client_set_limit=True)
    assert body["thinking_budget_tokens"] == 77


def test_unknown_effort_falls_back_to_default():
    body = {"reasoning_effort": "turbo"}
    _apply_local_effort(body, client_set_limit=True)
    assert body["thinking_budget_tokens"] == 2048
    assert body["reasoning_effort"] == "medium"


def test_engine_without_reasoning_effort_support_omits_template_field():
    body = {}
    _apply_local_effort(body, client_set_limit=False, supports_reasoning_effort=False)
    assert "reasoning_effort" not in body
    assert body["thinking_budget_tokens"] == 2048


def test_reasoning_effort_passthrough_keeps_none_and_xhigh():
    body = {"reasoning_effort": "none"}
    _apply_local_effort(body, client_set_limit=True, supports_reasoning_effort=True, pass_reasoning_effort=True)
    assert body["reasoning_effort"] == "none"
    body = {"reasoning_effort": "xhigh"}
    _apply_local_effort(body, client_set_limit=True, supports_reasoning_effort=True, pass_reasoning_effort=True)
    assert body["reasoning_effort"] == "xhigh"
