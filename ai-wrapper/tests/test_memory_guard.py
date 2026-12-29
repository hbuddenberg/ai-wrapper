"""Memory guards: leave RAM/VRAM free for other host processes, and unload an
engine that has been idle for an hour so VRAM and RAM come back.

- ENGINE_RAM_RESERVE_MB (default 1024): the engine container is started with a
  podman --memory cap = host MemTotal - reserve, so the rest of the host keeps it.
- ENGINE_VRAM_RESERVE_MB (default 128): after load, free VRAM is queried; a model
  that leaves less than the reserve is stopped and the swap fails with 503 telling
  why. Reserve 0 disables both checks.
- ENGINE_IDLE_UNLOAD_S (default 3600): the maintenance loop stops an engine that
  served no request for that long (VRAM + RAM freed); 0 disables it.
"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main

TOTAL_MIB = 16000
ENTRY = {"alias": "m", "engine": "llama-cuda", "folder": "m", "file": "m.gguf", "args": {}}


@pytest.fixture(autouse=True)
def clear_state():
    main.active_alias = None
    main._swapping = False
    main._inflight = 0
    main._engine_idle_since = None


class FakePodman:
    def __init__(self):
        self.calls = []

    async def __call__(self, *args, timeout=None):
        self.calls.append(args)
        if args[0] == "inspect":
            return 0, "running 0\n", ""
        if args[0] == "run":
            return 0, "cid\n", ""
        if args[0] == "container":
            return 1, "", ""
        return 0, "", ""


async def _ok_health(*_a, **_k):
    return httpx.Response(200)


def _start(entry=ENTRY):
    fake = FakePodman()
    patches = [patch.object(main, "_podman_exec", fake),
               patch.object(main, "VRAM_COOLDOWN_S", 0),
               patch.object(main, "ENGINE_PULL", False),
               patch.object(httpx.AsyncClient, "get", _ok_health),
               patch.object(main, "_host_mem_total_mib", return_value=TOTAL_MIB),
               patch.object(main, "_warmup_engine", AsyncMock())]
    return fake, patches


# ---------- RAM reserve: --memory cap on the engine container ----------

@pytest.mark.asyncio
async def test_engine_container_gets_a_ram_cap_leaving_the_reserve_to_the_host():
    fake, ps = _start()
    ps.append(patch.object(main, "ENGINE_RAM_RESERVE_MB", 1024))
    ps.append(patch.object(main, "_free_vram_mib", AsyncMock(return_value=None)))
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    engine_run = next(c for c in fake.calls if c[0] == "run" and "nvidia-smi" not in c)
    assert "--memory" in engine_run
    assert engine_run[engine_run.index("--memory") + 1] == f"{TOTAL_MIB - 1024}m"


@pytest.mark.asyncio
async def test_no_ram_cap_when_the_reserve_is_zero():
    fake, ps = _start()
    ps.append(patch.object(main, "ENGINE_RAM_RESERVE_MB", 0))
    ps.append(patch.object(main, "_free_vram_mib", AsyncMock(return_value=None)))
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    engine_run = next(c for c in fake.calls if c[0] == "run" and "nvidia-smi" not in c)
    assert "--memory" not in engine_run


def test_host_mem_total_is_read_from_meminfo(tmp_path, monkeypatch):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16218376 kB\nMemAvailable:   9477504 kB\n")
    assert main._host_mem_total_mib(f) == round(16218376 / 1024)


# ---------- VRAM reserve: stop a model that leaves the GPU full ----------

@pytest.mark.asyncio
async def test_model_leaving_less_vram_than_the_reserve_is_stopped_and_reported():
    fake, ps = _start()
    ps.append(patch.object(main, "ENGINE_RAM_RESERVE_MB", 0))
    ps.append(patch.object(main, "ENGINE_VRAM_RESERVE_MB", 256))
    ps.append(patch.object(main, "_free_vram_mib", AsyncMock(return_value=120)))
    [p.start() for p in ps]
    try:
        with pytest.raises(HTTPException) as ei:
            await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    d = ei.value.detail
    assert ei.value.status_code == 503
    assert "'m'" in d and "120 MiB" in d and "256 MiB" in d and "reserve" in d
    assert ("rm", "--ignore", "-f", main.ENGINE_CONTAINER) in [c[:4] for c in fake.calls]
    assert main.active_alias is None


@pytest.mark.asyncio
async def test_model_leaving_enough_vram_loads():
    fake, ps = _start()
    ps.append(patch.object(main, "ENGINE_RAM_RESERVE_MB", 0))
    ps.append(patch.object(main, "ENGINE_VRAM_RESERVE_MB", 256))
    ps.append(patch.object(main, "_free_vram_mib", AsyncMock(return_value=700)))
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    assert sum(c[0] == "stop" for c in fake.calls) == 1  # only the swap-out, no stop of the new engine


@pytest.mark.asyncio
async def test_unmeasurable_vram_does_not_block_the_load():
    fake, ps = _start()
    ps.append(patch.object(main, "ENGINE_RAM_RESERVE_MB", 0))
    ps.append(patch.object(main, "ENGINE_VRAM_RESERVE_MB", 256))
    ps.append(patch.object(main, "_free_vram_mib", AsyncMock(return_value=None)))
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    assert sum(c[0] == "stop" for c in fake.calls) == 1  # only the swap-out, no stop of the new engine


# ---------- idle unload after an hour unused ----------

@pytest.mark.asyncio
async def test_idle_engine_is_unloaded_after_the_idle_window():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 3601
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", new_callable=AsyncMock) as stop, \
         patch.object(main, "VRAM_COOLDOWN_S", 0):
        out = await main._idle_unload_if_due()
    stop.assert_awaited_once()
    assert out == "m"
    assert main.active_alias is None and main._swapping is False


@pytest.mark.asyncio
async def test_recently_used_engine_is_kept():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 100
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", new_callable=AsyncMock) as stop:
        assert await main._idle_unload_if_due() is None
    stop.assert_not_awaited()
    assert main.active_alias == "m"


@pytest.mark.asyncio
async def test_busy_engine_is_never_unloaded():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 99999
    main._inflight = 1
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", new_callable=AsyncMock) as stop:
        assert await main._idle_unload_if_due() is None
    stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_idle_unload_can_be_disabled_with_zero():
    main.active_alias = "m"
    main._engine_idle_since = 0.0
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 0), \
         patch.object(main, "stop_engine", new_callable=AsyncMock) as stop:
        assert await main._idle_unload_if_due() is None
    stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_releasing_the_last_request_starts_the_idle_clock():
    main.active_alias = "m"
    main._inflight = 1
    main._engine_idle_since = None
    await main.release_engine()
    assert main._engine_idle_since is not None
    main._inflight = 1  # another request is still running
    await main.release_engine()
    assert main._engine_idle_since is not None  # unchanged, kept from the first release


def test_reserve_defaults_and_env():
    assert main.ENGINE_RAM_RESERVE_MB == 1024
    assert main.ENGINE_VRAM_RESERVE_MB == 128
    assert main.ENGINE_IDLE_UNLOAD_S == 3600.0


# ---------- verifier gaps: guards under races and podman hiccups ----------

@pytest.mark.asyncio
@pytest.mark.parametrize("out,rc,expected", [
    ("5684\n", 0, 5684), ("  700  \n", 0, 700), ("N/A\n", 0, None),
    ("5684 MiB\n", 0, None), ("", 0, None), ("5684\n", 1, None),
])
async def test_free_vram_parsing(out, rc, expected):
    async def podman(*a, timeout=None):
        return rc, out, ""
    with patch.object(main, "_podman_exec", podman):
        assert await main._free_vram_mib("img") == expected


@pytest.mark.asyncio
async def test_free_vram_timeout_is_none():
    async def podman(*a, timeout=None):
        raise main.PodmanTimeout("nvidia-smi timed out")
    with patch.object(main, "_podman_exec", podman):
        assert await main._free_vram_mib("img") is None


@pytest.mark.asyncio
async def test_vram_reject_through_acquire_leaves_clean_state():
    fake, ps = _start()
    ps += [patch.object(main, "ENGINE_RAM_RESERVE_MB", 0),
           patch.object(main, "ENGINE_VRAM_RESERVE_MB", 256),
           patch.object(main, "_free_vram_mib", AsyncMock(return_value=100)),
           patch.object(main, "get_engine_schema", AsyncMock(return_value=None))]
    [p.start() for p in ps]
    try:
        with pytest.raises(HTTPException):
            await main.acquire_engine("m", ENTRY)
    finally:
        [p.stop() for p in ps]
    assert main.active_alias is None and main._swapping is False and main._inflight == 0


@pytest.mark.asyncio
async def test_idle_unload_podman_timeout_clears_swapping_and_alias():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 4000
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", AsyncMock(side_effect=main.PodmanTimeout("stop"))):
        out = await main._idle_unload_if_due()
    assert out == "m"
    assert main.active_alias is None and main._swapping is False and main._engine_idle_since is None


@pytest.mark.asyncio
async def test_idle_unload_runtime_error_clears_swapping_and_propagates():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 4000
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", AsyncMock(side_effect=RuntimeError("still exists"))):
        with pytest.raises(RuntimeError):
            await main._idle_unload_if_due()
    assert main._swapping is False


@pytest.mark.asyncio
async def test_request_waiting_during_idle_unload_reloads_the_engine():
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 4000
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop():
        started.set()
        await release.wait()

    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", slow_stop), \
         patch.object(main, "get_engine_schema", AsyncMock(return_value=None)), \
         patch.object(main, "start_engine", new_callable=AsyncMock) as start:
        unload = asyncio.create_task(main._idle_unload_if_due())
        await started.wait()
        req = asyncio.create_task(main.acquire_engine("m", ENTRY))
        await asyncio.sleep(0.05)
        start.assert_not_awaited()          # waits for the unload to finish
        release.set()
        await unload
        await asyncio.wait_for(req, 2)
    start.assert_awaited_once()
    assert main.active_alias == "m" and main._inflight == 1


@pytest.mark.asyncio
async def test_a_request_finishing_while_the_unload_waits_keeps_the_engine():
    """Race: the idle stamp is re-read under the guard, so a request that used the
    engine while the unload waited for the guard is not stomped on."""
    main.active_alias = "m"
    main._engine_idle_since = asyncio.get_running_loop().time() - 4000
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), \
         patch.object(main, "stop_engine", new_callable=AsyncMock) as stop:
        async with main._guard:            # simulate the request holding the guard
            task = asyncio.create_task(main._idle_unload_if_due())
            await asyncio.sleep(0.05)
            main._engine_idle_since = asyncio.get_running_loop().time()  # it just served
        out = await task
    assert out is None and stop.await_count == 0 and main.active_alias == "m"


@pytest.mark.asyncio
async def test_unknown_memtotal_is_logged_and_leaves_no_cap(caplog):
    fake, ps = _start()
    ps += [patch.object(main, "_host_mem_total_mib", return_value=None),
           patch.object(main, "ENGINE_RAM_RESERVE_MB", 1024),
           patch.object(main, "ENGINE_VRAM_RESERVE_MB", 0)]
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    engine_run = next(c for c in fake.calls if c[0] == "run" and "nvidia-smi" not in c)
    assert "--memory" not in engine_run
    assert any("MemTotal unknown" in r.message for r in caplog.records)


def test_env_number_zero_negative_and_garbage():
    assert main._env_number("MEMGUARD_UNSET_FOR_TEST", 3600.0) == 3600.0
    assert main._env_number("MEMGUARD_UNSET_FOR_TEST_ZERO", 0.0) == 0.0
    import os
    os.environ["MEMGUARD_T"] = "0"
    assert main._env_number("MEMGUARD_T", 3600.0) == 0.0
    os.environ["MEMGUARD_T"] = "-5"
    assert main._env_number("MEMGUARD_T", 3600.0) == 3600.0
    os.environ["MEMGUARD_T"] = "abc"
    assert main._env_number("MEMGUARD_T", 3600.0) == 3600.0
    os.environ["MEMGUARD_T"] = "120.5"
    assert main._env_number("MEMGUARD_T", 3600.0) == 120.5
    del os.environ["MEMGUARD_T"]


@pytest.mark.asyncio
async def test_unmatched_release_warns_clamps_and_stamps(caplog):
    with caplog.at_level("WARNING"):
        await main.release_engine()
    assert main._inflight == 0 and main._engine_idle_since is not None
    assert any("without a matching acquire" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_persistent_preload_sets_idle_stamp_and_ages_out():
    entry = {"alias": "d", "engine": "llama-cuda", "folder": "d", "file": "d.gguf", "args": {}}

    async def no_maint():
        pass
    with patch.object(main, "WRAPPER_MODE", "persistent"), patch.object(main, "DEFAULT_MODEL", "d"), \
         patch.object(main, "API_KEY", "k"), patch.object(main, "scan_registry", return_value={"d": entry}), \
         patch.object(main, "podman_rc", AsyncMock(return_value=0)), \
         patch.object(main, "stop_engine", AsyncMock()), patch.object(main, "start_engine", AsyncMock()), \
         patch.object(main, "_maintenance_loop", no_maint):
        async with main.lifespan(main.app):
            stamp = main._engine_idle_since
    assert stamp is not None
    main.active_alias = "d"
    main._engine_idle_since = stamp - 4000
    with patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600), patch.object(main, "stop_engine", AsyncMock()) as st:
        assert await main._idle_unload_if_due() == "d"
    assert st.await_count == 1 and main.active_alias is None and main._swapping is False


@pytest.mark.asyncio
async def test_vram_is_measured_after_a_warmup_request():
    """CUDA graphs and the MTP draft are allocated on the first decode: measuring right
    after /health overestimates free VRAM, so a 1-token warm-up runs first."""
    order = []

    async def warmup(engine=None):
        order.append("warmup")

    async def free(image):
        order.append("measure")
        return 200
    fake, ps = _start()
    ps += [patch.object(main, "ENGINE_RAM_RESERVE_MB", 0),
           patch.object(main, "ENGINE_VRAM_RESERVE_MB", 128),
           patch.object(main, "_warmup_engine", warmup),
           patch.object(main, "_free_vram_mib", free)]
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    assert order == ["warmup", "measure"]


@pytest.mark.asyncio
async def test_warmup_failure_does_not_block_the_load():
    async def warmup():
        raise RuntimeError("warmup blew up")
    fake, ps = _start()
    ps += [patch.object(main, "ENGINE_RAM_RESERVE_MB", 0),
           patch.object(main, "ENGINE_VRAM_RESERVE_MB", 128),
           patch.object(main, "_warmup_engine", warmup),
           patch.object(main, "_free_vram_mib", AsyncMock(return_value=200))]
    [p.start() for p in ps]
    try:
        await main.start_engine(ENTRY)
    finally:
        [p.stop() for p in ps]
    assert sum(c[0] == "stop" for c in fake.calls) == 1
