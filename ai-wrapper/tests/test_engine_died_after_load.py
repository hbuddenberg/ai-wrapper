"""An engine that dies AFTER loading must not stay the active alias.

Before this, a crash after a successful load (e.g. OOM on a long prompt) left
active_alias pointing at the dead container: every later request for that model
took the fast path to a dead engine and failed at once, and nothing reloaded it.
"""
import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main

ENTRY = {"alias": "m", "engine": "llama-cuda", "folder": "m", "file": "m.gguf", "args": {}}
DEAD = "exit code 139: E ggml_cuda: out of memory"


@pytest.fixture(autouse=True)
def clear_state():
    main.active_alias = "m"
    main._swapping = False
    main._inflight = 1          # the request under test holds the engine
    main._engine_idle_since = None
    yield
    main.active_alias = None
    main._inflight = 0


class _Req:
    async def is_disconnected(self):
        return False


class _CutClient:
    """httpx.AsyncClient whose upstream call fails like a dying engine."""

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, *a, **k):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    def stream(self, *a, **k):
        class _Cm:
            async def __aenter__(self_inner):
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

            async def __aexit__(self_inner, *a):
                return False
        return _Cm()


async def _collect(gen):
    return [c async for c in gen]


@pytest.mark.asyncio
async def test_stream_cut_by_a_dead_engine_reports_it_and_clears_the_alias():
    with patch.object(main.httpx, "AsyncClient", _CutClient), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)):
        chunks = await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))

    payload = json.loads(b"".join(chunks).decode().strip().removeprefix("data: "))
    assert payload["error"]["code"] == 503
    assert "died" in payload["error"]["message"] and DEAD in payload["error"]["message"]
    assert main.active_alias is None          # next request reloads the model
    assert main._inflight == 0                # the slot was still released


@pytest.mark.asyncio
async def test_stream_cut_while_engine_still_runs_keeps_the_alias():
    with patch.object(main.httpx, "AsyncClient", _CutClient), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=None)):
        with pytest.raises(httpx.RemoteProtocolError):
            await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))
    assert main.active_alias == "m"
    assert main._inflight == 0


@pytest.mark.asyncio
async def test_non_stream_request_to_a_dead_engine_is_503_with_reason():
    with patch.object(main.httpx, "AsyncClient", _CutClient), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)):
        with pytest.raises(HTTPException) as ei:
            await main._post_upstream("http://x", {}, "m")
    assert ei.value.status_code == 503
    assert "'m'" in ei.value.detail and DEAD in ei.value.detail
    assert main.active_alias is None


@pytest.mark.asyncio
async def test_idle_engine_that_died_is_reloaded_on_the_next_request():
    main._inflight = 0
    main._engine_idle_since = asyncio.get_running_loop().time() - main.ENGINE_IDLE_RECHECK_S - 1
    with patch.object(main, "get_engine_schema", AsyncMock(return_value=None)), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)), \
         patch.object(main, "start_engine", new_callable=AsyncMock) as start:
        await main.acquire_engine("m", ENTRY)
    start.assert_awaited_once()
    assert main.active_alias == "m" and main._inflight == 1


@pytest.mark.asyncio
async def test_idle_engine_still_running_takes_the_fast_path():
    main._inflight = 0
    main._engine_idle_since = asyncio.get_running_loop().time() - main.ENGINE_IDLE_RECHECK_S - 1
    exit_reason = AsyncMock(return_value=None)
    with patch.object(main, "get_engine_schema", AsyncMock(return_value=None)), \
         patch.object(main, "_engine_exit_reason", exit_reason), \
         patch.object(main, "start_engine", new_callable=AsyncMock) as start:
        await main.acquire_engine("m", ENTRY)
    exit_reason.assert_awaited_once()
    start.assert_not_awaited()
    assert main._inflight == 1


@pytest.mark.asyncio
async def test_recently_used_engine_is_not_rechecked():
    main._inflight = 0
    main._engine_idle_since = asyncio.get_running_loop().time()
    exit_reason = AsyncMock(return_value=DEAD)
    with patch.object(main, "get_engine_schema", AsyncMock(return_value=None)), \
         patch.object(main, "_engine_exit_reason", exit_reason), \
         patch.object(main, "start_engine", new_callable=AsyncMock) as start:
        await main.acquire_engine("m", ENTRY)
    exit_reason.assert_not_awaited()
    start.assert_not_awaited()


class _MidStreamCutClient(_CutClient):
    """Sends two chunks (the second a partial SSE line), then the engine dies."""

    def stream(self, *a, **k):
        class _Resp:
            status_code = 200

            async def aiter_bytes(self_inner):
                yield b'data: {"x": 1}\n\n'
                yield b'data: {"partial'
                raise httpx.RemoteProtocolError("peer closed connection")

        class _Cm:
            async def __aenter__(self_inner):
                return _Resp()

            async def __aexit__(self_inner, *a):
                return False
        return _Cm()


@pytest.mark.asyncio
async def test_midstream_death_keeps_sent_data_and_appends_a_clean_error_event():
    with patch.object(main.httpx, "AsyncClient", _MidStreamCutClient), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)):
        chunks = await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))
    assert chunks[:2] == [b'data: {"x": 1}\n\n', b'data: {"partial']
    tail = chunks[2].decode()
    assert tail.startswith("\n\ndata: ")   # starts a fresh SSE event after the partial line
    assert json.loads(tail.strip().removeprefix("data: "))["error"]["code"] == 503
    assert main.active_alias is None and main._inflight == 0


@pytest.mark.asyncio
async def test_died_with_other_requests_in_flight_reload_waits_for_them():
    main._inflight = 2
    with patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)):
        assert await main._engine_died("m") == DEAD
    assert main.active_alias is None and main._inflight == 2
    with patch.object(main, "get_engine_schema", AsyncMock(return_value=None)), \
         patch.object(main, "start_engine", new_callable=AsyncMock) as start:
        task = asyncio.create_task(main.acquire_engine("m", ENTRY))
        await asyncio.sleep(0.05)
        start.assert_not_awaited()              # still draining the two old requests
        await main.release_engine()
        await main.release_engine()
        await asyncio.wait_for(task, 2)
    start.assert_awaited_once()
    assert main.active_alias == "m" and main._inflight == 1


@pytest.mark.asyncio
async def test_died_never_clears_during_a_swap():
    main._swapping = True
    with patch.object(main, "_engine_exit_reason", AsyncMock(return_value=DEAD)):
        await main._engine_died("m")
    assert main.active_alias == "m"


@pytest.mark.asyncio
async def test_exit_reason_survives_a_podman_logs_timeout():
    async def podman(*a, timeout=None):
        if a[0] == "inspect":
            return 0, "exited 137\n", ""
        if a[0] == "logs":
            raise main.PodmanTimeout("podman logs timed out")
        return 0, "", ""
    with patch.object(main, "_podman_exec", podman):
        assert await main._engine_exit_reason() == "exit code 137"
