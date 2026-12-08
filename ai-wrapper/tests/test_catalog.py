import asyncio
import os

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import catalog  # noqa: E402

BASE = {"binary": "agy", "fallback_binary": "agy", "max_concurrency": 2, "timeout_s": 300.0, "context_length": 1048576,
        "max_output_tokens": 8192, "default_effort": "medium", "supports_effort": True, "supports_reasoning": True,
        "supports_reasoning_effort": True, "supports_tools": True, "supports_vision": True, "acp_adapter": None,
        "acp_model": None, "max_prompt_bytes": 100000}
PROVIDERS = {"agy": {"binary": "agy", "default_context_length": 500000,
                     "models": {"gemini-4-hydrogen": {}, "gemini-3.8-flash": {}}},
             "claude": {"binary": "claude", "acp_adapter": "claude-agent-acp",
                        "models": {"claude-opus-5-5": {"acp_model": "opus"}, "claude-haiku-5-5": {"acp_model": "haiku"}}}}


def registry():
    return {
        "gemini-4-hydrogen": {**BASE, "provider": "agy"},
        "gemini-3.8-flash": {**BASE, "provider": "agy"},
        "claude-opus-5-5": {**BASE, "provider": "claude", "acp_model": "opus", "supports_effort": True},
        "claude-haiku-5-5": {**BASE, "provider": "claude", "acp_model": "haiku"},
    }


def test_empty_state_keeps_the_static_registry():
    out, redirects = catalog.apply(registry(), PROVIDERS, catalog.CatalogState())
    assert set(out) == set(registry()) and redirects == {}


def test_agy_retired_models_disappear_and_new_ones_appear_with_defaults():
    state = catalog.CatalogState(agy_models={"gemini-4-hydrogen", "gemini-5-nova", "claude-x-9"})
    out, _ = catalog.apply(registry(), PROVIDERS, state)
    assert "gemini-3.8-flash" not in out
    new = out["gemini-5-nova"]
    assert new["context_length"] == 500000 and new["supports_effort"] is True and new["acp_model"] is None
    assert out["claude-x-9"]["supports_effort"] is False  # not a gemini: no effort control assumed
    assert out["claude-opus-5-5"]["provider"] == "claude"  # other providers untouched


def test_claude_alias_follows_the_concrete_model_and_old_id_redirects():
    state = catalog.CatalogState(claude_aliases={"opus": "claude-opus-5-6", "haiku": "claude-haiku-5-5"})
    out, redirects = catalog.apply(registry(), PROVIDERS, state)
    assert "claude-opus-5-5" not in out and out["claude-opus-5-6"]["acp_model"] == "opus"
    assert redirects == {"claude-opus-5-5": "claude-opus-5-6"}
    assert "claude-haiku-5-5" in out


def test_refresh_discovers_and_reports_changes():
    state = catalog.CatalogState()

    async def lm(entry):
        return ["gemini-4-hydrogen", "gemini-5-nova"]

    async def ra(entry, alias):
        return {"opus": "claude-opus-5-6", "haiku": "claude-haiku-5-5"}[alias]

    diff = asyncio.run(catalog.refresh(PROVIDERS, state, list_models=lm, resolve_alias=ra))
    assert state.agy_models == {"gemini-4-hydrogen", "gemini-5-nova"}
    assert state.claude_aliases["opus"] == "claude-opus-5-6" and state.errors == {}
    assert "gemini-5-nova" in diff["added"] and state.version == 1 and state.refreshed_at is not None


def test_failed_refresh_never_removes_what_was_known():
    state = catalog.CatalogState(agy_models={"gemini-4-hydrogen"}, claude_aliases={"opus": "claude-opus-5-5"})

    async def boom(entry):
        raise RuntimeError("agy down")

    async def none(entry, alias):
        return None

    asyncio.run(catalog.refresh(PROVIDERS, state, list_models=boom, resolve_alias=none))
    assert state.agy_models == {"gemini-4-hydrogen"} and state.claude_aliases["opus"] == "claude-opus-5-5"
    assert "agy" in state.errors and "claude:opus" in state.errors and state.refreshed_at is None


def test_empty_discovery_is_treated_as_failure():
    state = catalog.CatalogState(agy_models={"gemini-4-hydrogen"})

    async def empty(entry):
        return []

    async def ra(entry, alias):
        return None

    asyncio.run(catalog.refresh(PROVIDERS, state, list_models=empty, resolve_alias=ra))
    assert state.agy_models == {"gemini-4-hydrogen"} and "agy" in state.errors


def test_pinned_variant_survives_when_agy_cli_recognises_it():
    reg = registry()
    reg["gemini-4-hydrogen-high"] = {**BASE, "provider": "agy", "supports_effort": False}
    state = catalog.CatalogState(agy_models={"gemini-4-hydrogen"}, agy_valid={"gemini-4-hydrogen-high"})
    out, _ = catalog.apply(reg, PROVIDERS, state)
    assert "gemini-4-hydrogen-high" in out and "gemini-3.8-flash" not in out


def test_refresh_reads_the_cli_list_but_never_auto_adds_from_it():
    state = catalog.CatalogState()

    async def lm(entry):
        return ["gemini-4-hydrogen"]

    async def extra(entry):
        return ["gemini-4-hydrogen-high", "gemini-4-hydrogen-low"]

    async def ra(entry, alias):
        return None

    asyncio.run(catalog.refresh(PROVIDERS, state, list_models=lm, resolve_alias=ra, list_extra=extra))
    assert state.agy_valid == {"gemini-4-hydrogen-high", "gemini-4-hydrogen-low"}
    out, _ = catalog.apply(registry(), PROVIDERS, state)
    assert "gemini-4-hydrogen-low" not in out  # only ACP-advertised ids are added by themselves
