"""T6 (odd/tasks/engine-alternatives.md): multi-engine dialects in ai-wrapper.

The wrapper must launch llama-strata (env-driven entrypoint), llama-rstrata
(rustingstrata serve) and llama-ingx (llama-server fork) exactly like the
llama-switch renderer does, keep the existing llama-server engines'
commands byte-identical, and authenticate to engines that require a key.
"""
import asyncio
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

def test_engine_volume_args_rstrata_and_strata(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "/hostcache")
    monkeypatch.setattr(main.os, "makedirs", lambda *a, **k: None)  # never touch the real /hostcache
    assert main._engine_volume_args("llama-rstrata") == [
        "-v", "/hostcache/llama-rstrata:/cache:z"]
    assert main._engine_volume_args("llama-strata") == [
        "-v", "/hostcache/llama-strata:/data:z"]
    assert main._engine_volume_args("llama-betelgeuse") == []


def test_strata_env_args(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    entry = _entry("llama-strata", "qwen4", "pack.strata",
                   args={"ctx_size": 32768, "extra": ["kv-resident=16384"]},
                   env={"FAMILY": "qwen4-35b-a3b"})
    env = dict(main._engine_env_args(entry, "engine-key"))
    assert env["MODEL_PATH"] == "/models/qwen4/pack.strata"
    assert env["CONTEXT"] == "32768"
    assert env["PORT"] == str(main.ENGINE_PORT)
    assert env["STRATA_SET"] == "kv-resident=16384"
    assert env["API_KEY"] == "engine-key"  # per-launch engine key, never the client key
    assert "client-key" not in env.values()
    assert env["FAMILY"] == "qwen4-35b-a3b"  # [model] env passes through


def test_strata_env_args_user_env_wins():
    entry = _entry("llama-strata", "qwen4", "pack.strata",
                   args={"ctx_size": 8192}, env={"CONTEXT": "16k"})
    env = dict(main._engine_env_args(entry, "engine-key"))
    assert env["CONTEXT"] == "16k"


def test_engine_auth_headers(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    assert main._engine_auth_headers("llama-strata") == {
        "Authorization": "Bearer engine-key"}
    assert main._engine_auth_headers("llama-rstrata") == {
        "Authorization": "Bearer engine-key"}
    assert main._engine_auth_headers("llama-betelgeuse") == {}
    assert main._engine_auth_headers("llama-ingx") == {}


def test_engine_auth_headers_empty_without_engine_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "")
    assert main._engine_auth_headers("llama-strata") == {}


def test_rstrata_command_carries_engine_key_not_client_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    entry = _entry("llama-rstrata", "qwen4")
    cmd = main.build_engine_command(entry, "engine-key")
    assert cmd[cmd.index("--api-key") + 1] == "engine-key"
    assert "client-key" not in cmd


def test_rstrata_command_without_engine_key_has_no_api_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    cmd = main.build_engine_command(_entry("llama-rstrata", "qwen4"))
    assert "--api-key" not in cmd and "client-key" not in cmd


def test_llama_server_engines_get_no_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    cmd = main.build_engine_command(_entry("llama-betelgeuse", "q"), "engine-key")
    assert "engine-key" not in cmd and "client-key" not in cmd and "--api-key" not in cmd
    assert main._engine_env_args(_entry("llama-betelgeuse", "q"), "engine-key") == {}


def test_strata_env_without_engine_key_has_no_api_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    env = main._engine_env_args(_entry("llama-strata", "q", "p.strata"))
    assert "API_KEY" not in env and "client-key" not in env.values()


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
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setitem(main._registry, "qwen4-strata",
                        _entry("llama-strata", "qwen4-strata", "p.strata"))
    asyncio.run(main._post_upstream("http://llama-engine:8080/v1/chat/completions",
                                     {"messages": []}, "qwen4-strata"))
    assert calls and calls[0].get("Authorization") == "Bearer engine-key"


def test_post_upstream_no_auth_for_llama_server(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setitem(main._registry, "qwen4-bel",
                        _entry("llama-betelgeuse", "qwen4-bel"))
    asyncio.run(main._post_upstream("http://llama-engine:8080/v1/chat/completions",
                                     {"messages": []}, "qwen4-bel"))
    assert calls and "Authorization" not in calls[0]


def test_warmup_sends_engine_auth(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    monkeypatch.setattr(main.httpx, "AsyncClient", _fake_client(calls))
    monkeypatch.setattr(main, "active_alias", None)  # warm-up runs before it is set
    asyncio.run(main._warmup_engine("llama-strata"))
    assert calls and calls[0].get("Authorization") == "Bearer engine-key"


# --- streaming path (R3-002) -----------------------------------------------------

def _stream_client(calls, status=200):
    class _Resp:
        status_code = status

        async def aread(self):
            return b"{}"

        async def aiter_bytes(self):
            yield b"data: [DONE]\n\n"

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None, headers=None, **kw):
            calls.append(headers or {})

            class _Cm:
                async def __aenter__(s):
                    return _Resp()

                async def __aexit__(s, *exc):
                    return False
            return _Cm()
    return _Client


@pytest.mark.parametrize("engine", ["llama-strata", "llama-rstrata"])
def test_upstream_chunks_sends_engine_key(monkeypatch, engine):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    monkeypatch.setattr(main.httpx, "AsyncClient", _stream_client(calls))
    monkeypatch.setitem(main._registry, "m", _entry(engine, "m", "p.gguf"))
    monkeypatch.setattr(main, "active_alias", "m")

    async def run():
        return [c async for c in main._upstream_chunks("http://x", {})]
    assert asyncio.run(run()) == [b"data: [DONE]\n\n"]
    assert calls == [{"Authorization": "Bearer engine-key"}]


def test_upstream_chunks_no_auth_for_llama_server(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "")
    monkeypatch.setattr(main.httpx, "AsyncClient", _stream_client(calls))
    monkeypatch.setitem(main._registry, "m", _entry("llama-betelgeuse", "m"))
    monkeypatch.setattr(main, "active_alias", "m")

    async def run():
        return [c async for c in main._upstream_chunks("http://x", {})]
    asyncio.run(run())
    assert calls == [{}]  # no Authorization header at all


# --- per-launch engine key (R1-001) ----------------------------------------------

def _drive_start_engine(monkeypatch, entry, client_key="client-key"):
    """Run start_engine against fakes; return the podman run argv."""
    import asyncio
    seen = {}

    async def fake_podman(*args, **kw):
        if args and args[0] == "run":
            seen["run"] = list(args)
        return ""

    async def fake_rc(*a, **k):
        return 1

    class _H:
        status_code = 200

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *e):
            return False

        async def get(self, *a, **k):
            return _H()

    async def no_sleep(*a, **k):
        return None

    monkeypatch.setattr(main, "API_KEY", client_key)
    monkeypatch.setattr(main, "podman", fake_podman)
    monkeypatch.setattr(main, "podman_rc", fake_rc)
    monkeypatch.setattr(main.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(main.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(main, "ENGINE_PULL", False)
    monkeypatch.setattr(main, "ENGINE_VRAM_RESERVE_MB", 0)
    monkeypatch.setattr(main, "ENGINE_RAM_RESERVE_MB", 0)
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "")
    asyncio.run(main.start_engine(entry))
    return seen["run"]


def test_start_engine_rstrata_uses_random_engine_key(monkeypatch):
    run = _drive_start_engine(monkeypatch, _entry("llama-rstrata", "q", "m.gguf"))
    assert "client-key" not in run
    key = run[run.index("--api-key") + 1]
    assert len(key) >= 32 and key == main._engine_key
    assert main._engine_auth_headers("llama-rstrata") == {"Authorization": f"Bearer {key}"}


def test_start_engine_strata_env_has_engine_key_not_client_key(monkeypatch):
    run = _drive_start_engine(monkeypatch, _entry("llama-strata", "q", "p.strata"))
    envs = [run[i + 1] for i, a in enumerate(run) if a == "-e"]
    assert not any("client-key" in e for e in envs)
    key_env = [e for e in envs if e.startswith("API_KEY=")]
    assert key_env == [f"API_KEY={main._engine_key}"] and len(main._engine_key) >= 32


def test_engine_key_is_generated_even_without_wrapper_key(monkeypatch):
    run = _drive_start_engine(monkeypatch, _entry("llama-rstrata", "q", "m.gguf"), client_key="")
    assert len(run[run.index("--api-key") + 1]) >= 32


def test_engine_key_rotates_per_launch(monkeypatch):
    entry = _entry("llama-rstrata", "q", "m.gguf")
    k1 = _drive_start_engine(monkeypatch, entry)
    k1 = k1[k1.index("--api-key") + 1]
    k2 = _drive_start_engine(monkeypatch, entry)
    k2 = k2[k2.index("--api-key") + 1]
    assert k1 != k2


def test_start_engine_llama_server_gets_no_key(monkeypatch):
    run = _drive_start_engine(monkeypatch, _entry("llama-betelgeuse", "q", "m.gguf"))
    assert "--api-key" not in run and "client-key" not in run
    assert not any(a.startswith("API_KEY=") for a in run)
    assert main._engine_key == ""
    assert main._engine_auth_headers("llama-betelgeuse") == {}


def test_stop_engine_clears_engine_key(monkeypatch):
    import asyncio

    async def fake_podman(*a, **k):
        return ""

    async def fake_rc(*a, **k):
        return 1
    monkeypatch.setattr(main, "podman", fake_podman)
    monkeypatch.setattr(main, "podman_rc", fake_rc)
    monkeypatch.setattr(main, "_engine_key", "stale")
    asyncio.run(main.stop_engine())
    assert main._engine_key == ""


# --- host cache dir is created by the wrapper (R3-003) ---------------------------

def test_engine_volume_args_creates_host_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", str(tmp_path / "cache"))
    main._engine_volume_args("llama-strata")
    assert (tmp_path / "cache" / "llama-strata").is_dir()
    main._engine_volume_args("llama-betelgeuse")
    assert not (tmp_path / "cache" / "llama-betelgeuse").exists()


def test_engine_volume_args_survives_unwritable_dir(monkeypatch, caplog):
    def boom(*a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "/nope")
    monkeypatch.setattr(main.os, "makedirs", boom)
    with caplog.at_level(logging.WARNING):
        got = main._engine_volume_args("llama-rstrata")
    assert got == ["-v", "/nope/llama-rstrata:/cache:z"]
    assert any("/nope/llama-rstrata" in r.message for r in caplog.records)


# --- STRATA_SET words must be KEY=VALUE (R3-004) ---------------------------------

@pytest.mark.parametrize("bad", ["--mmap-experts", "mmap-experts", "=x", "a b=1",
                                 "--kv=q8", "-K=v", ".x=1"])
def test_strata_extra_must_be_key_value(bad):
    entry = _entry("llama-strata", "q", "p.strata", args={"extra": ["kv=1", bad]})
    with pytest.raises(main.HTTPException) as ei:
        main._engine_env_args(entry, "k")
    assert ei.value.status_code == 503 and repr(bad) in ei.value.detail


def test_strata_extra_key_value_accepted():
    entry = _entry("llama-strata", "q", "p.strata",
                   args={"extra": ["moe_cache_mib=2400", "a.b-c=", "threads=4", "KV=q8", "a.b-c_d="]})
    assert main._engine_env_args(entry, "k")["STRATA_SET"] == (
        "moe_cache_mib=2400 a.b-c= threads=4 KV=q8 a.b-c_d=")


def test_start_engine_rejects_bad_strata_extra_before_podman_run(monkeypatch):
    entry = _entry("llama-strata", "q", "p.strata", args={"extra": ["--mmap-experts"]})
    with pytest.raises(main.HTTPException):
        _drive_start_engine(monkeypatch, entry)


def _patch_start_fakes(monkeypatch):
    """Fake stop_engine/podman/httpx for start_engine; returns the ordered call log."""
    log = []

    async def fake_stop():
        log.append("stop")

    async def fake_podman(*args, **kw):
        log.append(args[0])
        return ""

    async def fake_rc(*a, **k):
        return 1

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *e):
            return False

        async def get(self, *a, **k):
            return type("H", (), {"status_code": 200})()

    async def no_sleep(*a, **k):
        return None

    monkeypatch.setattr(main, "stop_engine", fake_stop)
    monkeypatch.setattr(main, "podman", fake_podman)
    monkeypatch.setattr(main, "podman_rc", fake_rc)
    monkeypatch.setattr(main.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(main.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(main, "ENGINE_PULL", False)
    monkeypatch.setattr(main, "ENGINE_VRAM_RESERVE_MB", 0)
    monkeypatch.setattr(main, "ENGINE_RAM_RESERVE_MB", 0)
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "")
    return log


def test_start_engine_bad_strata_extra_keeps_the_running_engine(monkeypatch):
    log = _patch_start_fakes(monkeypatch)
    monkeypatch.setattr(main, "active_alias", "running")
    monkeypatch.setattr(main, "_engine_key", "old-key")
    entry = _entry("llama-strata", "q", "p.strata", args={"extra": ["--mmap-experts"]})
    with pytest.raises(main.HTTPException) as ei:
        asyncio.run(main.start_engine(entry))
    assert ei.value.status_code == 503
    assert ei.value.detail == (
        "Invalid extra '--mmap-experts' for engine llama-strata (model 'q'): "
        "STRATA_SET words must be KEY=VALUE without a leading '--'")
    assert log == []  # stop_engine and podman never called
    assert main.active_alias == "running" and main._engine_key == "old-key"


@pytest.mark.parametrize("bad", ["--kv=q8", "-K=v", ".x=1"])
def test_start_engine_rejects_dash_or_dot_led_strata_key_before_stop(monkeypatch, bad):
    log = _patch_start_fakes(monkeypatch)
    entry = _entry("llama-strata", "q", "p.strata", args={"extra": [bad]})
    with pytest.raises(main.HTTPException) as ei:
        asyncio.run(main.start_engine(entry))
    assert ei.value.status_code == 503 and repr(bad) in ei.value.detail
    assert log == []  # stop_engine and podman never called


def test_start_engine_podman_run_failure_clears_engine_key(monkeypatch):
    log = _patch_start_fakes(monkeypatch)
    boom = RuntimeError("podman run boom")

    async def failing_podman(*args, **kw):
        log.append(args[0])
        if args[0] == "run":
            raise boom
        return ""

    monkeypatch.setattr(main, "podman", failing_podman)
    monkeypatch.setattr(main, "active_alias", "running")
    monkeypatch.setattr(main, "_engine_key", "")
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(main.start_engine(_entry("llama-rstrata", "q", "m.gguf")))
    assert ei.value is boom  # the original exception, unchanged
    assert log == ["stop", "run"]
    assert main._engine_key == ""
    assert main.active_alias == "running"  # start_engine never sets it; acquire_engine does


def test_start_engine_valid_strata_extra_still_stops_before_run(monkeypatch):
    log = _patch_start_fakes(monkeypatch)
    entry = _entry("llama-strata", "q", "p.strata", args={"extra": ["threads=4"]})
    asyncio.run(main.start_engine(entry))
    assert log[0] == "stop" and "run" in log and log.index("stop") < log.index("run")


# --- strata mmproj warning (R3-005) ----------------------------------------------

def test_strata_mmproj_warns(caplog):
    entry = _entry("llama-strata", "qwen4", "pack.strata", args={"mmproj": "mm.gguf"})
    with caplog.at_level(logging.WARNING):
        assert main.build_engine_command(entry) == ["run"]
    assert any("mmproj" in r.message.lower() and "llama-strata" in r.message
               for r in caplog.records)


# --- llama-fermion (odd/tasks/fermion-engine.md T4b, S2-S3) -------------------------

def test_engine_ports_include_fermion():
    assert main.ENGINE_PORTS["llama-fermion"] == 5129
    assert main.ENGINE_PORTS["llama-strata"] == 5127  # neighbours unchanged


def test_fermion_command_carries_engine_key_not_client_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    entry = _entry("llama-fermion", "neutrino-2", "ignored.weights",
                   args={"ctx_size": 65536, "extra": ["--kv", "compact", "--parallel", "1"]})
    cmd = main.build_engine_command(entry, "engine-key")
    assert cmd == ["fermion", "serve", "neutrino-2",
                   "--host", "0.0.0.0", "--port", str(main.ENGINE_PORT),
                   "--ctx", "65536", "--served-model-name", "neutrino-2",
                   "--api-key", "engine-key",
                   "--kv", "compact", "--parallel", "1"]
    assert "client-key" not in cmd


def test_fermion_command_without_ctx_or_key():
    cmd = main.build_engine_command(_entry("llama-fermion", "neutrino-2"))
    assert cmd == ["fermion", "serve", "neutrino-2",
                   "--host", "0.0.0.0", "--port", str(main.ENGINE_PORT),
                   "--served-model-name", "neutrino-2"]


def test_fermion_mmproj_warns_and_skips(caplog):
    entry = _entry("llama-fermion", "neutrino-2", args={"mmproj": "mm.gguf"})
    with caplog.at_level(logging.WARNING):
        cmd = main.build_engine_command(entry)
    assert "--mmproj" not in cmd and "mm.gguf" not in cmd
    assert any("mmproj" in r.message.lower() and "llama-fermion" in r.message
               for r in caplog.records)


def test_fermion_env_args():
    env = main._engine_env_args(_entry("llama-fermion", "neutrino-2"), "engine-key")
    assert env == {"FERMION_MODEL_DIR": "/models/neutrino-2",
                   "HF_HUB_OFFLINE": "1", "FERMION_NO_UPDATE_CHECK": "1"}


def test_fermion_env_args_user_env_wins():
    entry = _entry("llama-fermion", "neutrino-2", env={"HF_HUB_OFFLINE": "0", "FERMION_HOME": "/data"})
    env = main._engine_env_args(entry, "engine-key")
    assert env["HF_HUB_OFFLINE"] == "0" and env["FERMION_HOME"] == "/data"
    assert env["FERMION_MODEL_DIR"] == "/models/neutrino-2"


def test_fermion_volume_args(monkeypatch):
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "/hostcache")
    monkeypatch.setattr(main.os, "makedirs", lambda *a, **k: None)
    assert main._engine_volume_args("llama-fermion") == ["-v", "/hostcache/llama-fermion:/data:z"]


def test_fermion_volume_args_creates_host_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", str(tmp_path / "cache"))
    main._engine_volume_args("llama-fermion")
    assert (tmp_path / "cache" / "llama-fermion").is_dir()


def test_fermion_auth_headers_use_engine_key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    assert main._engine_auth_headers("llama-fermion") == {"Authorization": "Bearer engine-key"}


def test_upstream_chunks_sends_engine_key_for_fermion(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "API_KEY", "client-key")
    monkeypatch.setattr(main, "_engine_key", "engine-key")
    monkeypatch.setattr(main.httpx, "AsyncClient", _stream_client(calls))
    monkeypatch.setitem(main._registry, "m", _entry("llama-fermion", "m"))
    monkeypatch.setattr(main, "active_alias", "m")

    async def run():
        return [c async for c in main._upstream_chunks("http://x", {})]
    asyncio.run(run())
    assert calls == [{"Authorization": "Bearer engine-key"}]


def test_start_engine_fermion_run_args(monkeypatch):
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", "")
    run = _drive_start_engine(monkeypatch, _entry("llama-fermion", "neutrino-2", "x.weights",
                                                  args={"ctx_size": 65536}))
    assert "client-key" not in run
    key = run[run.index("--api-key") + 1]
    assert len(key) >= 32 and key == main._engine_key
    envs = [run[i + 1] for i, a in enumerate(run) if a == "-e"]
    assert sorted(envs) == ["FERMION_MODEL_DIR=/models/neutrino-2",
                            "FERMION_NO_UPDATE_CHECK=1", "HF_HUB_OFFLINE=1"]
    assert "--userns=keep-id" in run
    assert "5129:8080" in run


def test_start_engine_fermion_mounts_data_volume(monkeypatch, tmp_path):
    _patch_start_fakes(monkeypatch)
    runs = []

    async def fake_podman(*args, **kw):
        if args[0] == "run":
            runs.append(list(args))
        return ""
    monkeypatch.setattr(main, "podman", fake_podman)
    monkeypatch.setattr(main, "ENGINE_CACHE_HOST_DIR", str(tmp_path))
    asyncio.run(main.start_engine(_entry("llama-fermion", "neutrino-2", "x.weights")))
    run = runs[0]
    assert run[run.index(f"{tmp_path}/llama-fermion:/data:z") - 1] == "-v"


@pytest.mark.parametrize("engine", ["llama-betelgeuse", "llama-rstrata", "llama-strata"])
def test_userns_keep_id_only_for_fermion(monkeypatch, engine):
    run = _drive_start_engine(monkeypatch, _entry(engine, "q", "m.gguf"))
    assert not any(a.startswith("--userns") for a in run)
    assert not any(a.startswith("FERMION_") or a.startswith("HF_HUB") for a in run)
