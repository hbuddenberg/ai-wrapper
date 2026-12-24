import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import ctxlimits  # noqa: E402
import main  # noqa: E402

AUTH = {"Authorization": "Bearer test-key"}


@pytest.fixture(autouse=True)
def _auth(tmp_path, monkeypatch):
    # main.API_KEY is read once at import (the dev shell or another test module may set it)
    monkeypatch.setattr(main, "API_KEY", "test-key")
    monkeypatch.setattr(main, "KEYS_FILE", tmp_path / "no-keys")

# --------------------------------------------------------------------- ctxlimits (pure)


def test_parse_upstream_limits_reads_known_field_names_and_skips_unknown():
    payload = {"data": [
        {"id": "a", "context_window": 1048576, "max_output_tokens": 65536},
        {"id": "b", "max_input_tokens": 200000, "max_completion_tokens": 8000},
        {"id": "c", "context_length": 32768},
        {"id": "image-model", "mode": "image_generation"},          # no window: skipped, not guessed
        {"id": "bad", "context_window": "lots"},
        {"context_window": 5},                                       # no id
    ]}
    assert ctxlimits.parse_upstream_limits(payload) == {
        "a": {"context_length": 1048576, "max_output_tokens": 65536},
        "b": {"context_length": 200000, "max_output_tokens": 8000},
        "c": {"context_length": 32768},
    }
    assert ctxlimits.parse_upstream_limits({"data": "x"}) == {}
    assert ctxlimits.parse_upstream_limits(None) == {}


def test_prompt_budget_scales_with_window_and_respects_transport_cap():
    big = ctxlimits.prompt_budget_bytes(1_048_576, 128_000, None)
    small = ctxlimits.prompt_budget_bytes(131_072, 8_192, None)
    assert big > small > ctxlimits.MIN_BUDGET_BYTES
    assert big > 2_000_000                                            # 1M window is not squeezed into 100 KB
    assert ctxlimits.prompt_budget_bytes(1_048_576, 65_536, 100_000) == 100_000   # agy transport cap wins
    assert ctxlimits.prompt_budget_bytes(1_000, 5_000, None) == ctxlimits.MIN_BUDGET_BYTES  # never zero


def test_check_fits_counts_text_and_requested_output_but_not_image_payloads():
    ok = {"messages": [{"role": "user", "content": "hola"}]}
    assert ctxlimits.check_fits(ok, 1000) is None

    huge = {"messages": [{"role": "user", "content": "x" * 40_000}]}          # ~10k tokens
    err = ctxlimits.check_fits(huge, 5_000)["error"]
    assert err["code"] == "context_length_exceeded" and "5000" in err["message"]

    wants_out = {"messages": [{"role": "user", "content": "x" * 4_000}], "max_tokens": 4_500}  # 1k + 4.5k > 5k
    assert ctxlimits.check_fits(wants_out, 5_000)["error"]["code"] == "context_length_exceeded"

    image = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "mira"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 3_000_000}}]}]}
    assert ctxlimits.check_fits(image, 8_000) is None                          # 3 MB of base64 ≠ 3M/4 tokens


# --------------------------------------------------------------------- CLI registry

CLI_TOML = '''
[providers.agy]
max_prompt_bytes = 100000
default_context_length = 1048576
default_max_output_tokens = 65536
[providers.agy.models]
"gemini-x" = { }

[providers.claude]
default_context_length = 1048576
default_max_output_tokens = 128000
[providers.claude.models]
"claude-big" = { acp_model = "opus" }
"claude-small" = { acp_model = "haiku", context_length = 200000, max_output_tokens = 64000 }

[providers.legacy]
[providers.legacy.models]
"old" = { }
'''


@pytest.fixture
def cli_registry(tmp_path, monkeypatch):
    f = tmp_path / "cli.toml"
    f.write_text(CLI_TOML)
    monkeypatch.setattr(main, "CLI_PROVIDERS_FILE", f)
    monkeypatch.setattr(main, "_cli_registry_mtime", None)
    return main.scan_cli_registry()


def test_cli_models_advertise_their_real_window_not_a_hardcoded_one(cli_registry):
    assert cli_registry["claude-big"]["context_length"] == 1_048_576
    assert cli_registry["claude-big"]["max_output_tokens"] == 128_000
    assert cli_registry["claude-small"]["context_length"] == 200_000           # per-model override wins
    assert cli_registry["gemini-x"]["context_length"] == 1_048_576             # provider default, not 128000
    assert cli_registry["old"]["context_length"] == 128_000                    # no info anywhere: legacy default


def test_cli_prompt_budget_follows_each_window_and_agy_keeps_its_transport_cap(cli_registry):
    assert cli_registry["gemini-x"]["prompt_budget_bytes"] == 100_000
    assert cli_registry["claude-big"]["prompt_budget_bytes"] > 2_000_000
    assert cli_registry["claude-small"]["prompt_budget_bytes"] < cli_registry["claude-big"]["prompt_budget_bytes"]


def test_chat_route_hands_the_derived_budget_to_the_prompt_builder(cli_registry, monkeypatch):
    seen = {}

    def fake_build(messages, tools=None, max_bytes=None, native_images=False):
        seen["max_bytes"] = max_bytes
        raise RuntimeError("stop here")

    monkeypatch.setattr(main, "_build_cli_prompt", fake_build)
    monkeypatch.setattr(main, "scan_registry", lambda: {})
    client = TestClient(main.app, raise_server_exceptions=False)
    client.post("/v1/chat/completions", headers=AUTH,
                json={"model": "claude-big", "messages": [{"role": "user", "content": "hi"}]})
    assert seen["max_bytes"] == cli_registry["claude-big"]["prompt_budget_bytes"] > 2_000_000


# --------------------------------------------------------------------- API registry + discovery

API_TOML = '''
[providers.up]
base_url = "https://up.example/v1"
api_key = "k"
[providers.up.models]
"learned" = { }
"pinned" = { context_length = 50000, max_output_tokens = 1000 }
"unknown" = { }
'''

UPSTREAM = {"data": [
    {"id": "learned", "context_window": 1048576, "max_output_tokens": 65536},
    {"id": "pinned", "context_window": 999999999},
]}


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    f = tmp_path / "api.toml"
    f.write_text(API_TOML)
    monkeypatch.setattr(main, "API_PROVIDERS_FILE", f)
    monkeypatch.setattr(main, "_api_registry_mtime", None)
    monkeypatch.setattr(main, "_api_limits", {})
    monkeypatch.setattr(main, "_api_limits_attempted", None)
    return f


REAL_ASYNC_CLIENT = httpx.AsyncClient  # captured once: re-patching must not wrap an earlier fake


def fake_upstream(monkeypatch, handler):
    monkeypatch.setattr(main.httpx, "AsyncClient",
                        lambda **kw: REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kw))


def test_api_window_comes_from_config_then_upstream_then_default(api_env, monkeypatch):
    fake_upstream(monkeypatch, lambda req: httpx.Response(200, json=UPSTREAM))
    assert main.scan_api_registry()["learned"]["context_source"] == "default"   # before discovery
    result = asyncio.run(main.refresh_api_limits())
    assert result["ok"] is True
    reg = main.scan_api_registry()                                              # cache invalidated by new limits
    assert (reg["learned"]["context_length"], reg["learned"]["max_output_tokens"]) == (1_048_576, 65_536)
    assert reg["learned"]["context_source"] == "upstream"
    assert (reg["pinned"]["context_length"], reg["pinned"]["max_output_tokens"]) == (50_000, 1_000)
    assert reg["pinned"]["context_source"] == "config"                          # explicit config is an override
    assert reg["unknown"]["context_length"] == 200_000 and reg["unknown"]["context_source"] == "default"


def test_refresh_sends_the_provider_key_to_its_own_models_endpoint(api_env, monkeypatch):
    seen = {}

    def handler(req):
        seen["url"], seen["auth"] = str(req.url), req.headers.get("authorization")
        return httpx.Response(200, json=UPSTREAM)

    fake_upstream(monkeypatch, handler)
    asyncio.run(main.refresh_api_limits())
    assert seen == {"url": "https://up.example/v1/models", "auth": "Bearer k"}


def test_failed_refresh_keeps_previously_learned_windows(api_env, monkeypatch):
    fake_upstream(monkeypatch, lambda req: httpx.Response(200, json=UPSTREAM))
    asyncio.run(main.refresh_api_limits())
    fake_upstream(monkeypatch, lambda req: httpx.Response(503, text="down"))
    result = asyncio.run(main.refresh_api_limits())
    assert result["ok"] is False and "up" in result["errors"]
    assert main.scan_api_registry()["learned"]["context_length"] == 1_048_576   # not blanked by the outage


# --------------------------------------------------------------------- preflight on the routes


def test_api_route_rejects_a_request_that_cannot_fit_with_a_clear_400(api_env, monkeypatch):
    monkeypatch.setattr(main, "scan_registry", lambda: {})
    monkeypatch.setattr(main, "scan_cli_registry", lambda: {})
    called = []

    async def fake_run(*a, **k):
        called.append(1)
        return {"ok": True}

    monkeypatch.setattr(main, "_run_api_completion", fake_run)
    client = TestClient(main.app)
    too_big = {"model": "pinned", "messages": [{"role": "user", "content": "x" * 400_000}]}  # ~100k tok > 50k
    r = client.post("/v1/chat/completions", headers=AUTH, json=too_big)
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded" and not called

    fits = {"model": "pinned", "messages": [{"role": "user", "content": "hola"}]}
    assert client.post("/v1/chat/completions", headers=AUTH, json=fits).status_code == 200 and called


def test_local_route_rejects_a_request_larger_than_ctx_size(monkeypatch):
    monkeypatch.setattr(main, "scan_registry", lambda: {"tiny": {"args": {"ctx_size": 1000}, "engine": "llama-cuda"}})
    acquired = []

    async def fake_acquire(*a, **k):
        acquired.append(1)
        raise RuntimeError("engine must not be touched")

    monkeypatch.setattr(main, "acquire_engine", fake_acquire)
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "tiny", "messages": [{"role": "user", "content": "x" * 20_000}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
    assert not acquired                                                          # no engine swap for a doomed request


def test_local_preflight_ignores_the_server_injected_default_output_budget(monkeypatch):
    # A short prompt on a small-window model must still reach the engine: the wrapper's own
    # default max_tokens (DEFAULT_MAX_TOKENS / effort budgets) is not a client request.
    monkeypatch.setattr(main, "scan_registry", lambda: {"tiny": {"args": {"ctx_size": 4096}, "engine": "llama-cuda"}})
    monkeypatch.setattr(main, "DEFAULT_MAX_TOKENS", 4096)
    acquired = []

    async def fake_acquire(*a, **k):
        acquired.append(1)
        raise RuntimeError("stop here")

    monkeypatch.setattr(main, "acquire_engine", fake_acquire)
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "tiny", "messages": [{"role": "user", "content": "hola"}]})
    assert r.status_code != 400 and acquired


def test_local_preflight_counts_the_client_requested_output(monkeypatch):
    monkeypatch.setattr(main, "scan_registry", lambda: {"tiny": {"args": {"ctx_size": 4096}, "engine": "llama-cuda"}})

    async def fake_acquire(*a, **k):
        raise RuntimeError("engine must not be touched")

    monkeypatch.setattr(main, "acquire_engine", fake_acquire)
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "tiny", "max_tokens": 8000, "messages": [{"role": "user", "content": "hola"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"


def test_models_endpoint_advertises_real_windows(cli_registry, api_env, monkeypatch):
    monkeypatch.setattr(main, "scan_registry", lambda: {})
    client = TestClient(main.app)
    items = {m["id"]: m for m in client.get("/v1/models", headers=AUTH).json()["data"]}
    assert items["claude-big"]["context_length"] == 1_048_576
    assert items["claude-big"]["max_output_tokens"] == 128_000
    assert items["pinned"]["context_length"] == 50_000
