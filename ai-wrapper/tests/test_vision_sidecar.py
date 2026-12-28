"""Vision sidecar: a small VLM on the CPU gives vision to local models that have none.

A request with image parts for a local model without `mmproj` is bridged: every
image is described by the sidecar (`vision-sidecar` config, llama-server on CPU,
same engine network) and the image part is replaced by a text part with the
description, so the text model can answer about it. Models with `mmproj` (native
vision) are untouched. Descriptions are cached per image; the sidecar container is
started on first need, capped in RAM like the engine, and stopped after the idle
window.
"""
import asyncio
import sys
from collections import OrderedDict
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main

IMG = "data:image/png;base64,AAAA"
IMG2 = "data:image/png;base64,BBBB"


@pytest.fixture(autouse=True)
def clear_state():
    main._vision_cache.clear()
    main._vision_sidecar_started = False
    main._vision_sidecar_last_used = None
    yield
    main._vision_cache.clear()


def _body(*images, question="¿Qué dice la imagen?"):
    parts = [{"type": "text", "text": question}]
    parts += [{"type": "image_url", "image_url": {"url": u}} for u in images]
    return {"model": "m", "messages": [{"role": "user", "content": parts}]}


@pytest.mark.asyncio
async def test_image_part_is_replaced_by_the_sidecar_description():
    body = _body(IMG)
    with patch.object(main, "_describe_image", AsyncMock(return_value="Un gato negro sobre una silla")):
        changed = await main._apply_vision_bridge(body, {"ctx_size": 24576})
    assert changed is True
    parts = body["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "¿Qué dice la imagen?"}
    assert parts[1]["type"] == "text"
    assert "Un gato negro sobre una silla" in parts[1]["text"]
    assert "no puede ver" in parts[1]["text"]  # the text model is told it is a description
    assert all(p["type"] != "image_url" for p in parts)


@pytest.mark.asyncio
async def test_native_vision_models_are_untouched():
    body = _body(IMG)
    describe = AsyncMock(return_value="x")
    with patch.object(main, "_describe_image", describe):
        changed = await main._apply_vision_bridge(body, {"mmproj": "mmproj-F16.gguf"})
    assert changed is False
    assert body["messages"][0]["content"][1]["type"] == "image_url"
    describe.assert_not_awaited()


@pytest.mark.asyncio
async def test_plain_text_request_is_untouched():
    body = {"model": "m", "messages": [{"role": "user", "content": "hola"}]}
    with patch.object(main, "_describe_image", AsyncMock(return_value="x")) as describe:
        assert await main._apply_vision_bridge(body, {}) is False
    describe.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_images_are_both_described_and_a_missing_data_url_is_400():
    body = _body(IMG, IMG2, question="Comparalos")
    describe = AsyncMock(return_value="d")
    with patch.object(main, "_describe_image", describe):
        await main._apply_vision_bridge(body, {})
    assert describe.await_count == 2
    body = _body("https://example.com/cat.png")
    with patch.object(main, "_describe_image", AsyncMock(return_value="d")):
        with pytest.raises(HTTPException) as ei:
            await main._apply_vision_bridge(body, {})
    assert ei.value.status_code == 400 and "data:" in ei.value.detail


@pytest.mark.asyncio
async def test_description_is_cached_per_image():
    calls = []

    async def sidecar(url, question):
        calls.append(url)
        return "desc " + url[-4:]

    with patch.object(main, "_sidecar_describe", sidecar), \
         patch.object(main, "_ensure_vision_sidecar", AsyncMock()):
        a = await main._describe_image(IMG, "¿color?")
        b = await main._describe_image(IMG, "¿otra pregunta?")
        c = await main._describe_image(IMG2, "¿color?")
    assert a == b == "desc AAAA" and c == "desc BBBB"
    assert calls == [IMG, IMG2]                      # the same image is asked once
    assert len(main._vision_cache) == 2


@pytest.mark.asyncio
async def test_sidecar_is_started_once_and_stays_up():
    fake = AsyncMock(return_value=(0, "cid", ""))
    ok = AsyncMock(return_value=httpx.Response(200))
    with patch.object(main, "_podman_exec", fake), \
         patch.object(main, "scan_registry", return_value={"vision-sidecar": {"alias": "vision-sidecar", "engine": "llama-cuda", "folder": "vision-sidecar", "file": "vlm.gguf", "args": {"file": "vlm.gguf", "n_gpu_layers": 0}}}), \
         patch.object(httpx.AsyncClient, "get", ok):
        await main._ensure_vision_sidecar()
        await main._ensure_vision_sidecar()
    runs = [c for c in fake.await_args_list if c.args and c.args[0] == "run"]
    assert len(runs) == 1                              # podman run once (rm of a stale one may precede)
    assert main._vision_sidecar_started is True


@pytest.mark.asyncio
async def test_sidecar_failure_is_503_with_a_clear_message():
    async def dead_health(*a, **k):
        raise httpx.ConnectError("refused")
    with patch.object(main, "_podman_exec", AsyncMock(return_value=(0, "cid", ""))), \
         patch.object(main, "scan_registry", return_value={"vision-sidecar": {"alias": "vision-sidecar", "engine": "llama-cuda", "folder": "vision-sidecar", "file": "vlm.gguf", "args": {"file": "vlm.gguf", "n_gpu_layers": 0}}}), \
         patch.object(main, "VISION_SIDECAR_LOAD_TIMEOUT_S", 0.3), \
         patch.object(httpx.AsyncClient, "get", dead_health):
        with pytest.raises(HTTPException) as ei:
            await main._ensure_vision_sidecar()
    assert ei.value.status_code == 503 and "vision sidecar" in ei.value.detail.lower()


@pytest.mark.asyncio
async def test_sidecar_runs_on_cpu_with_the_ram_cap():
    calls = main._sidecar_run_args(
        {"alias": "vision-sidecar", "engine": "llama-cuda", "folder": "vision-sidecar",
         "file": "vlm.gguf", "args": {"file": "vlm.gguf", "mmproj": "mmproj-F16.gguf",
                                      "ctx_size": 4096, "n_gpu_layers": 0,
                                      "extra": ["--jinja"]}},
        16000, 1024)
    flat = " ".join(str(c) for c in calls)
    assert "--name" in calls and "vision-sidecar" in calls
    assert "--device" not in calls                     # CPU only: no GPU device
    assert "LD_LIBRARY_PATH=/usr/local/lib:/models/.vision-stubs" in calls  # stub libcuda
    assert "--memory" in calls and "14976m" in flat
    assert "--mmproj" in calls and "/models/vision-sidecar/mmproj-F16.gguf" in calls
    assert "-ngl" in calls and calls[calls.index("-ngl") + 1] == "0"


@pytest.mark.asyncio
async def test_idle_sidecar_is_stopped_after_the_idle_window():
    main._vision_sidecar_started = True
    main._vision_sidecar_last_used = asyncio.get_running_loop().time() - 4000
    fake = AsyncMock(return_value=(0, "", ""))
    with patch.object(main, "_podman_exec", fake), \
         patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600):
        out = await main._stop_idle_vision_sidecar()
    assert out is True and main._vision_sidecar_started is False
    joined = " ".join(str(c) for call in fake.await_args_list for c in call.args)
    assert "stop" in joined and "vision-sidecar" in joined


@pytest.mark.asyncio
async def test_recently_used_sidecar_is_kept():
    main._vision_sidecar_started = True
    main._vision_sidecar_last_used = asyncio.get_running_loop().time() - 10
    fake = AsyncMock(return_value=(0, "", ""))
    with patch.object(main, "_podman_exec", fake), \
         patch.object(main, "ENGINE_IDLE_UNLOAD_S", 3600):
        assert await main._stop_idle_vision_sidecar() is False
    fake.assert_not_awaited()


# ---------- verifier gaps: stale containers, lifespan cleanup, last_used ----------

SIDE = {"vision-sidecar": {"alias": "vision-sidecar", "engine": "llama-cuda", "folder": "vision-sidecar",
        "file": "v.gguf", "args": {"file": "v.gguf", "n_gpu_layers": 0}}}


@pytest.mark.asyncio
async def test_restart_after_describe_timeout_removes_old_container_first():
    main._vision_sidecar_started = True

    async def boom(*a, **k):
        raise httpx.ReadTimeout("slow")
    with patch.object(httpx.AsyncClient, "post", boom):
        with pytest.raises(HTTPException):
            await main._sidecar_describe(IMG, "")
    calls = []

    async def pex(*a, **k):
        calls.append(a)
        return 0, "cid", ""
    with patch.object(main, "_podman_exec", pex), patch.object(main, "scan_registry", return_value=SIDE), \
         patch.object(httpx.AsyncClient, "get", AsyncMock(return_value=httpx.Response(200))):
        await main._ensure_vision_sidecar()
    first_run = [i for i, a in enumerate(calls) if a[0] == "run"][0]
    assert any(a[0] == "rm" and "vision-sidecar" in a for a in calls[:first_run])


def test_lifespan_cleans_stale_sidecar():
    import inspect
    assert "VISION_SIDECAR_CONTAINER" in inspect.getsource(main.lifespan)


@pytest.mark.asyncio
async def test_describe_refreshes_last_used():
    main._vision_sidecar_last_used = 1.0
    with patch.object(main, "_sidecar_describe", AsyncMock(return_value="d")), \
         patch.object(main, "_ensure_vision_sidecar", AsyncMock()):
        await main._describe_image(IMG, "")
    assert main._vision_sidecar_last_used != 1.0


@pytest.mark.asyncio
async def test_concurrent_ensure_starts_once():
    calls = []

    async def pex(*a, **k):
        calls.append(a)
        await asyncio.sleep(0.05)
        return 0, "cid", ""
    with patch.object(main, "_podman_exec", pex), patch.object(main, "scan_registry", return_value=SIDE), \
         patch.object(httpx.AsyncClient, "get", AsyncMock(return_value=httpx.Response(200))):
        await asyncio.gather(*[main._ensure_vision_sidecar() for _ in range(5)])
    assert sum(1 for a in calls if a[0] == "run") == 1


@pytest.mark.asyncio
async def test_multi_message_roles_and_other_parts_preserved():
    other = {"type": "input_audio", "input_audio": {"data": "x"}}
    body = {"messages": [{"role": "system", "content": "sys"},
                         {"role": "user", "content": [{"type": "text", "text": "q1"}, {"type": "image_url", "image_url": {"url": IMG}}, other]},
                         {"role": "assistant", "content": "a"},
                         {"role": "user", "content": [{"type": "input_image", "image_url": IMG2}]},
                         {"role": "user", "content": [{"type": "input_image", "input_image": {"url": IMG}}]}]}
    with patch.object(main, "_describe_image", AsyncMock(return_value="D")):
        assert await main._apply_vision_bridge(body, {}) is True
    m = body["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "user"]
    assert m[0]["content"] == "sys" and m[2]["content"] == "a" and m[1]["content"][2] == other
    assert all(p.get("type") not in ("image_url", "input_image")
               for x in m if isinstance(x["content"], list) for p in x["content"])
