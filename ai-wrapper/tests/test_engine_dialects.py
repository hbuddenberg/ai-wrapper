"""T6 (odd/tasks/engine-alternatives.md): multi-engine dialects in ai-wrapper.

The wrapper must launch llama-strata (env-driven entrypoint), llama-rstrata
(rustingstrata serve) and llama-ingx (llama-server fork) exactly like the
llama-switch renderer does, keep the existing llama-server engines'
commands byte-identical, and authenticate to engines that require a key.
"""
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


def _entry(engine, alias, file="model.gguf", args=None, env=None):
    e = {"engine": engine, "alias": alias, "folder": alias, "file": file,
         "args": dict(args or {})}
    if env:
        e["env"] = env
    return e


# --- ENGINE_PORTS completeness ----------------------------------------------

def test_engine_ports_include_new_engines():
    assert main.ENGINE_PORTS["llama-ingx"] == 5125
    assert main.ENGINE_PORTS["llama-rstrata"] == 5126
    assert main.ENGINE_PORTS["llama-strata"] == 5127
    # the legacy engines keep their ports
    assert main.ENGINE_PORTS["llama-betelgeuse"] == 5124
    assert main.ENGINE_PORTS["llama-cuda"] == 5121


# --- build_engine_command dialects ------------------------------------------

def test_rstrata_command():
    entry = _entry("llama-rstrata", "qwen4", "m.gguf",
                   args={"ctx_size": 32768,
                         "extra": ["--kv", "q8", "--mtp", "1"]})
    cmd = main.build_engine_command(entry)
    assert cmd[:7] == ["rustingstrata", "serve", "--gpu", "--backend", "cuda",
                       "--model", "/models/qwen4/m.gguf"]
    assert "--ctx" in cmd and "32768" in cmd
    assert "--addr" in cmd and "0.0.0.0:8080" in cmd
    assert "--alias" in cmd and "qwen4" in cmd
    assert "--kv" in cmd and "q8" in cmd  # extra verbatim


def test_rstrata_mmproj_warns_and_skips(caplog):
    entry = _entry("llama-rstrata", "qwen4", args={"mmproj": "mm.gguf"})
    with caplog.at_level(logging.WARNING):
        cmd = main.build_engine_command(entry)
    assert "--mmproj" not in cmd
    assert any("mmproj" in r.message.lower() for r in caplog.records)


def test_strata_command_is_run():
    entry = _entry("llama-strata", "qwen4", "pack.strata", args={"ctx_size": 32768})
    assert main.build_engine_command(entry) == ["run"]


def test_ingx_uses_llama_server_cli():
    entry = _entry("llama-ingx", "qwen4", args={"ctx_size": 4096})
    cmd = main.build_engine_command(entry)
    assert cmd[0] == "llama-server" and "-c" in cmd and "4096" in cmd


# --- regression: existing llama-server engines unchanged ---------------------

def test_betelgeuse_command_regression():
    entry = _entry("llama-betelgeuse", "qwen4", "m.gguf", args={
        "ctx_size": 16384, "n_gpu_layers": 99, "flash_attn": True,
        "extra": ["--n-cpu-moe", "25", "--fit", "off"]})
    assert main.build_engine_command(entry) == [
        "llama-server", "-m", "/models/qwen4/m.gguf",
        "--host", "0.0.0.0", "--port", str(main.ENGINE_PORT),
        "-c", "16384", "-ngl", "99", "--flash-attn", "on",
        "--n-cpu-moe", "25", "--fit", "off"]


# --- engine launch extras (volumes, env, auth) -------------------------------

def test_engine_volume_args_rstrata_and_strata():
    main.ENGINE_CACHE_HOST_DIR = "/hostcache"
    assert main._engine_volume_args("llama-rstrata") == [
        "-v", "/hostcache/llama-rstrata:/cache:z"]
    assert main._engine_volume_args("llama-strata") == [
        "-v", "/hostcache/llama-strata:/data:z"]
    assert main._engine_volume_args("llama-betelgeuse") == []


def test_strata_env_args(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    entry = _entry("llama-strata", "qwen4", "pack.strata",
                   args={"ctx_size": 32768, "extra": ["kv-resident=16384"]},
                   env={"FAMILY": "qwen4-35b-a3b"})
    env = dict(main._engine_env_args(entry))
    assert env["MODEL_PATH"] == "/models/qwen4/pack.strata"
    assert env["CONTEXT"] == "32768"
    assert env["PORT"] == str(main.ENGINE_PORT)
    assert env["STRATA_SET"] == "kv-resident=16384"
    assert env["API_KEY"] == "sk-test"
    assert env["FAMILY"] == "qwen4-35b-a3b"  # [model] env passes through


def test_strata_env_args_user_env_wins(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    entry = _entry("llama-strata", "qwen4", "pack.strata",
                   args={"ctx_size": 8192}, env={"CONTEXT": "16k"})
    env = dict(main._engine_env_args(entry))
    assert env["CONTEXT"] == "16k"


def test_engine_auth_headers(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    assert main._engine_auth_headers("llama-strata") == {
        "Authorization": "Bearer sk-test"}
    assert main._engine_auth_headers("llama-rstrata") == {
        "Authorization": "Bearer sk-test"}
    assert main._engine_auth_headers("llama-betelgeuse") == {}
    assert main._engine_auth_headers("llama-ingx") == {}


def test_rstrata_command_carries_api_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    entry = _entry("llama-rstrata", "qwen4")
    cmd = main.build_engine_command(entry)
    assert "--api-key" in cmd and "sk-test" in cmd


# --- auth reaches the engine on every wrapper->engine call ----------------------

class _FakeResp:
    status_code = 200
    headers = {"content-type": "application/json"}
    content = b'{"ok": true}'

    def json(self):
        return {"ok": True}


def _fake_client(calls):
    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None, headers=None, **kw):
            calls.append(headers or {})
            return _FakeResp()
    return _Client


def test_post_upstream_sends_engine_auth(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setitem(main._registry, "qwen4-strata",
                        _entry("llama-strata", "qwen4-strata", "p.strata"))
    asyncio.run(main._post_upstream("http://llama-engine:8080/v1/chat/completions",
                                     {"messages": []}, "qwen4-strata"))
    assert calls and calls[0].get("Authorization") == "Bearer sk-test"


def test_post_upstream_no_auth_for_llama_server(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setitem(main._registry, "qwen4-bel",
                        _entry("llama-betelgeuse", "qwen4-bel"))
    asyncio.run(main._post_upstream("http://llama-engine:8080/v1/chat/completions",
                                     {"messages": []}, "qwen4-bel"))
    assert calls and "Authorization" not in calls[0]


def test_warmup_sends_engine_auth(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "sk-test")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setattr(main, "active_alias", None)  # warm-up runs before it is set
    asyncio.run(main._warmup_engine("llama-strata"))
    assert calls and calls[0].get("Authorization") == "Bearer sk-test"
