"""An engine that dies while loading must fail the swap at once, with its error.

Before this, the engine ran with `podman run --rm`: a crash during load removed the
container (and its logs) and the wrapper kept polling /health until load_timeout
(4-10 min) before answering a bare 503.
"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main

CRASH_LOG = (
    "0.01.0 W common_fit_params: failed to fit params: n_gpu_layers already set by user to 99, abort\n"
    "0.01.4 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 16383.34 MiB on device 0: cudaMalloc failed: out of memory\n"
    "0.01.4 E llama_model_load: error loading model: unable to allocate CUDA0 buffer\n"
    "0.01.4 E srv  server_run_i: exiting due to model loading error\n"
)

ENTRY = {"alias": "crashy", "engine": "llama-cuda", "folder": "crashy", "file": "m.gguf",
         "args": {"load_timeout": 600}}


@pytest.fixture(autouse=True)
def clear_state():
    main.active_alias = None
    main._swapping = False
    main._inflight = 0


class FakePodman:
    """Dispatch podman subcommands; the engine container is `state` after `run`."""

    def __init__(self, state="exited", exit_code=1, logs=CRASH_LOG):
        self.calls = []
        self.state, self.exit_code, self.logs = state, exit_code, logs
        self.created = False

    async def __call__(self, *args, timeout=None):
        self.calls.append(args)
        cmd = args[0]
        if cmd == "run":
            self.created = True
            return 0, "cid\n", ""
        if cmd == "inspect":
            if not self.created:
                return 125, "", "no such container"
            return 0, f"{self.state} {self.exit_code}\n", ""
        if cmd == "logs":
            return 0, "", self.logs  # llama-server logs to stderr
        if cmd == "container":  # `container exists` after stop+rm
            return 1, "", ""
        if cmd in ("stop", "rm"):
            self.created = False
        return 0, "", ""


async def _refuse(*_a, **_k):
    raise httpx.ConnectError("engine not up")


@pytest.mark.asyncio
async def test_engine_crash_during_load_fails_fast_with_its_error():
    fake = FakePodman()
    with patch.object(main, "_podman_exec", fake), \
         patch.object(main, "VRAM_COOLDOWN_S", 0), \
         patch.object(main, "ENGINE_PULL", False), \
         patch.object(httpx.AsyncClient, "get", _refuse):
        with pytest.raises(HTTPException) as ei:
            await asyncio.wait_for(main.start_engine(ENTRY), timeout=15)

    err = ei.value
    assert err.status_code == 503
    assert "'crashy'" in err.detail
    assert "exited during load" in err.detail
    assert "exit code 1" in err.detail
    assert "unable to allocate CUDA0 buffer" in err.detail
    run = next(c for c in fake.calls if c[0] == "run")
    assert "--rm" not in run  # the logs must survive the crash
    assert any(c[0] == "logs" for c in fake.calls)
    assert ("rm", "--ignore", "-f", main.ENGINE_CONTAINER) in fake.calls  # cleaned up after reading
    assert main.active_alias is None


@pytest.mark.asyncio
async def test_slow_but_alive_engine_still_waits_for_health():
    """A running (not crashed) engine keeps the old behaviour: wait for /health."""
    fake = FakePodman(state="running", exit_code=0)
    hits = {"n": 0}

    async def health(*_a, **_k):
        hits["n"] += 1
        if hits["n"] < 6:
            raise httpx.ConnectError("loading")
        return httpx.Response(200)

    with patch.object(main, "_podman_exec", fake), \
         patch.object(main, "VRAM_COOLDOWN_S", 0), \
         patch.object(main, "ENGINE_PULL", False), \
         patch.object(httpx.AsyncClient, "get", health):
        await asyncio.wait_for(main.start_engine(ENTRY), timeout=15)

    assert hits["n"] == 6
    assert not any(c[0] == "logs" for c in fake.calls)


def _patches(fake, get):
    return [patch.object(main, "_podman_exec", fake), patch.object(main, "VRAM_COOLDOWN_S", 0),
            patch.object(main, "ENGINE_PULL", False), patch.object(httpx.AsyncClient, "get", get)]


def _after_run(fake):
    i = next(i for i, c in enumerate(fake.calls) if c[0] == "run")
    return [c[0] for c in fake.calls[i:]]


def _health_after(n):
    hits = {"n": 0}

    async def health(*_a, **_k):
        hits["n"] += 1
        if hits["n"] < n:
            raise httpx.ConnectError("loading")
        return httpx.Response(200)
    return health


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["running", "created", "configured", "initialized"])
async def test_alive_engine_is_inspected_and_never_killed(state):
    fake = FakePodman(state=state, exit_code=0)
    ps = _patches(fake, _health_after(12))
    [p.start() for p in ps]
    try:
        await asyncio.wait_for(main.start_engine(ENTRY), timeout=15)
    finally:
        [p.stop() for p in ps]
    after = _after_run(fake)
    assert after.count("inspect") >= 2
    assert "logs" not in after and "rm" not in after


class HiccupPodman(FakePodman):
    """`inspect` fails (podman error or timeout) while the container still exists."""

    def __init__(self, mode):
        super().__init__(state="running", exit_code=0)
        self.mode = mode

    async def __call__(self, *args, timeout=None):
        if args[0] == "inspect":
            self.calls.append(args)
            if self.mode == "timeout":
                raise main.PodmanTimeout("podman inspect timed out")
            return (125, "", "database is locked") if self.mode == "error" else (0, "", "")
        if args[0] == "container" and self.created:  # `container exists`: still there
            self.calls.append(args)
            return 0, "", ""
        return await super().__call__(*args, timeout=timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["error", "timeout", "empty"])
async def test_podman_hiccup_never_kills_a_loading_engine(mode):
    fake = HiccupPodman(mode)
    ps = _patches(fake, _health_after(12))
    [p.start() for p in ps]
    try:
        await asyncio.wait_for(main.start_engine(ENTRY), timeout=15)
    finally:
        [p.stop() for p in ps]
    after = _after_run(fake)
    assert after.count("inspect") >= 2
    assert "logs" not in after and "rm" not in after and "stop" not in after


@pytest.mark.asyncio
async def test_cancel_during_exit_check_still_removes_engine():
    fake = FakePodman(state="running", exit_code=0)
    started = asyncio.Event()

    async def podman(*a, timeout=None):
        if a[0] == "inspect":
            started.set()
            await asyncio.sleep(100)
        return await fake(*a, timeout=timeout)

    ps = _patches(podman, _refuse)
    [p.start() for p in ps]
    try:
        task = asyncio.create_task(main.start_engine(ENTRY))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        [p.stop() for p in ps]
    assert "rm" in _after_run(fake)
    assert main.active_alias is None
