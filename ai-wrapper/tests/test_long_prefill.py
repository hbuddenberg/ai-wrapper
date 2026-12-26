"""Long prompts (100k+ tokens) can take more than 10 min of prefill before the first token.

Before this, the proxy read timeout to the engine was a fixed 600 s: a long prefill
ended in an unhandled httpx.ReadTimeout (HTTP 500), and a streaming client saw no
bytes at all for minutes, so its own idle timeout could fire first.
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


@pytest.fixture(autouse=True)
def clear_state():
    main.active_alias = "m"
    main._swapping = False
    main._inflight = 1
    yield
    main.active_alias = None
    main._inflight = 0


class _Req:
    def __init__(self, disconnect_after=None):
        self.calls = 0
        self.disconnect_after = disconnect_after

    async def is_disconnected(self):
        self.calls += 1
        return self.disconnect_after is not None and self.calls > self.disconnect_after


def _client(chunks, delay, seen):
    """Fake httpx.AsyncClient: waits `delay` s (the prefill), then streams `chunks`."""

    class _Resp:
        status_code = 200

        async def aiter_bytes(self):
            await asyncio.sleep(delay)
            for c in chunks:
                yield c

    class _Client:
        def __init__(self, *a, timeout=None, **k):
            seen["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, *a, **k):
            class _Cm:
                async def __aenter__(s):
                    return _Resp()

                async def __aexit__(s, *a):
                    return False
            return _Cm()

        async def post(self, *a, **k):
            raise httpx.ReadTimeout("timed out")
    return _Client


async def _collect(gen):
    return [c async for c in gen]


@pytest.mark.asyncio
async def test_slow_prefill_sends_keepalive_comments_then_the_data():
    seen = {}
    data = [b'data: {"x": 1}\n\n', b"data: [DONE]\n\n"]
    with patch.object(main.httpx, "AsyncClient", _client(data, 0.35, seen)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.1):
        chunks = await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))
    pings = [c for c in chunks if c == main.SSE_KEEPALIVE]
    assert len(pings) >= 2                       # the client saw bytes during the prefill
    assert [c for c in chunks if c != main.SSE_KEEPALIVE] == data   # data unchanged, in order
    assert main._inflight == 0


@pytest.mark.asyncio
async def test_fast_stream_has_no_keepalive():
    seen = {}
    data = [b'data: {"x": 1}\n\n', b"data: [DONE]\n\n"]
    with patch.object(main.httpx, "AsyncClient", _client(data, 0, seen)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.5):
        chunks = await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))
    assert chunks == data


@pytest.mark.asyncio
async def test_client_gone_during_prefill_stops_the_stream():
    seen = {}
    with patch.object(main.httpx, "AsyncClient", _client([b"data: late\n\n"], 5, seen)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.05):
        chunks = await asyncio.wait_for(
            _collect(main.stream_upstream("http://x", {}, _Req(disconnect_after=2), "m")), 2)
    assert b"data: late\n\n" not in chunks
    assert main._inflight == 0


@pytest.mark.asyncio
async def test_engine_read_timeout_is_configurable_and_used():
    seen = {}
    with patch.object(main.httpx, "AsyncClient", _client([], 0, seen)), \
         patch.object(main, "ENGINE_READ_TIMEOUT_S", 4321.0):
        await _collect(main.stream_upstream("http://x", {}, _Req(), "m"))
    assert seen["timeout"].read == 4321.0


@pytest.mark.asyncio
async def test_non_stream_read_timeout_is_504_with_a_clear_message():
    seen = {}
    with patch.object(main.httpx, "AsyncClient", _client([], 0, seen)), \
         patch.object(main, "_engine_exit_reason", AsyncMock(return_value=None)):
        with pytest.raises(HTTPException) as ei:
            await main._post_upstream("http://x", {}, "m")
    assert ei.value.status_code == 504
    assert "'m'" in ei.value.detail and "ENGINE_READ_TIMEOUT_S" in ei.value.detail
    assert "stream" in ei.value.detail
    assert main.active_alias == "m"             # a slow engine is not a dead engine


def test_engine_read_timeout_default_is_one_hour():
    assert main._parse_podman_timeout("ENGINE_READ_TIMEOUT_S_UNSET_FOR_TEST", 3600.0) == 3600.0
    assert main.ENGINE_READ_TIMEOUT_S >= 3600.0


# ---- verifier regressions: real httpx stack with a mocked transport ----

def _mock_client(handler):
    real = httpx.AsyncClient
    return lambda *a, **k: real(*a, transport=httpx.MockTransport(handler),
                                **{x: v for x, v in k.items() if x != "transport"})


class _Body(httpx.AsyncByteStream):
    def __init__(self, plan):
        self.plan = plan

    async def __aiter__(self):
        for p in self.plan:
            if isinstance(p, float):
                await asyncio.sleep(p)
            elif isinstance(p, Exception):
                raise p
            else:
                yield p


@pytest.mark.asyncio
async def test_keepalive_while_engine_withholds_headers_during_prefill():
    async def h(req):
        await asyncio.sleep(0.35)  # llama-server sends headers only with the first token
        return httpx.Response(200, stream=_Body([b"data: [DONE]\n\n"]))
    with patch.object(main.httpx, "AsyncClient", _mock_client(h)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.1):
        out = [c async for c in main.stream_upstream("http://x", {}, _Req(), "m")]
    assert out.count(main.SSE_KEEPALIVE) >= 2 and out[-1] == b"data: [DONE]\n\n"
    assert main._inflight == 0


@pytest.mark.asyncio
async def test_non_200_after_a_slow_prefill_is_still_an_error_event():
    async def h(req):
        await asyncio.sleep(0.2)
        return httpx.Response(400, json={"error": {"message": "too long", "code": 400}})
    with patch.object(main.httpx, "AsyncClient", _mock_client(h)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.05):
        out = [c async for c in main.stream_upstream("http://x", {}, _Req(), "m")]
    events = [c for c in out if c != main.SSE_KEEPALIVE]
    assert len(events) == 1 and json.loads(events[0].decode().removeprefix("data: "))["error"]["message"] == "too long"


@pytest.mark.asyncio
async def test_midstream_engine_death_still_yields_503_event():
    h = lambda req: httpx.Response(200, stream=_Body([b"data: 1\n\n", httpx.RemoteProtocolError("closed")]))
    with patch.object(main.httpx, "AsyncClient", _mock_client(h)), \
         patch.object(main, "_engine_died", AsyncMock(return_value="exited 139")):
        out = [c async for c in main.stream_upstream("http://x", {}, _Req(), "m")]
    assert out[0] == b"data: 1\n\n" and b'"code": 503' in out[-1] and main._inflight == 0


@pytest.mark.asyncio
async def test_no_keepalive_inside_a_split_event():
    h = lambda req: httpx.Response(200, stream=_Body([b'data: {"a":', 0.2, b'1}\n\n']))
    with patch.object(main.httpx, "AsyncClient", _mock_client(h)), \
         patch.object(main, "ENGINE_KEEPALIVE_S", 0.05):
        out = [c async for c in main.stream_upstream("http://x", {}, _Req(), "m")]
    assert out == [b'data: {"a":', b'1}\n\n']
