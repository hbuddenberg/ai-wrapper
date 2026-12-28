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
async def test_two_images_are_both_described_and_an_unsupported_scheme_is_400():
    body = _body(IMG, IMG2, question="Comparalos")
    describe = AsyncMock(return_value="d")
    with patch.object(main, "_describe_image", describe):
        await main._apply_vision_bridge(body, {})
    assert describe.await_count == 2
    body = _body("file:///etc/passwd")
    with patch.object(main, "_describe_image", AsyncMock(return_value="d")):
        with pytest.raises(HTTPException) as ei:
            await main._apply_vision_bridge(body, {})
    assert ei.value.status_code == 400 and "data:" in ei.value.detail and "http" in ei.value.detail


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


# ---------- images from http(s) URLs ----------

class _UrlClient:
    """Fake httpx.AsyncClient GET for _fetch_image_url."""

    def __init__(self, status=200, content=b"PNG", ctype="image/png", chunks=None):
        self.status, self.content, self.ctype, self.chunks = status, content, ctype, chunks
        self.urls = []

    def __call__(self, *a, **k):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def stream(self, method, url, **k):
        self.urls.append(url)
        self.headers = k.get("headers") or {}
        client = self

        class _Resp:
            status_code = client.status
            headers = {"content-type": client.ctype}

            async def aiter_bytes(self_inner):
                for c in (client.chunks or [client.content]):
                    yield c

        class _Cm:
            async def __aenter__(s):
                return _Resp()

            async def __aexit__(s, *a):
                return False
        return _Cm()


@pytest.mark.asyncio
async def test_http_url_is_downloaded_and_becomes_a_data_url():
    client = _UrlClient(content=b"\x89PNGdata")
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])):
        out = await main._fetch_image_url("https://example.com/cat.png")
    assert out == "data:image/png;base64," + __import__("base64").b64encode(b"\x89PNGdata").decode()
    assert client.urls == ["https://example.com/cat.png"]
    assert client.headers.get("User-Agent") == main.VISION_USER_AGENT


@pytest.mark.asyncio
async def test_url_image_flows_through_the_bridge():
    client = _UrlClient(content=b"IMG")
    body = _body("https://example.com/cat.png")

    async def describe(data_url, question):
        assert data_url.startswith("data:image/png;base64,")
        return "Un gato"
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])), \
         patch.object(main, "_sidecar_describe", describe), \
         patch.object(main, "_ensure_vision_sidecar", AsyncMock()):
        await main._apply_vision_bridge(body, {})
    assert "Un gato" in body["messages"][0]["content"][1]["text"]


@pytest.mark.asyncio
async def test_private_and_loopback_urls_are_rejected():
    for host in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "::1", "169.254.169.254"):
        with patch.object(main, "_host_addrs", AsyncMock(return_value=[host])), \
             patch.object(main.httpx, "AsyncClient", _UrlClient()):
            with pytest.raises(HTTPException) as ei:
                await main._fetch_image_url("http://internal/x.png")
        assert ei.value.status_code == 400 and "private" in ei.value.detail.lower()


@pytest.mark.asyncio
async def test_large_or_non_image_downloads_are_rejected():
    with patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])):
        with patch.object(main.httpx, "AsyncClient", _UrlClient(ctype="text/html")):
            with pytest.raises(HTTPException) as ei:
                await main._fetch_image_url("https://example.com/page")
        assert ei.value.status_code == 400 and "image" in ei.value.detail.lower()
        big = [b"x" * (1024 * 1024)] * (main.VISION_URL_MAX_BYTES // (1024 * 1024) + 1)
        with patch.object(main.httpx, "AsyncClient", _UrlClient(chunks=big)):
            with pytest.raises(HTTPException) as ei:
                await main._fetch_image_url("https://example.com/big.png")
        assert ei.value.status_code == 400 and "too large" in ei.value.detail.lower()
        with patch.object(main.httpx, "AsyncClient", _UrlClient(status=404)):
            with pytest.raises(HTTPException) as ei:
                await main._fetch_image_url("https://example.com/missing.png")
        assert ei.value.status_code == 502


@pytest.mark.asyncio
async def test_same_url_is_downloaded_once_because_the_description_is_cached():
    client = _UrlClient(content=b"IMG")
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])), \
         patch.object(main, "_sidecar_describe", AsyncMock(return_value="gato")), \
         patch.object(main, "_ensure_vision_sidecar", AsyncMock()):
        a = await main._describe_image("https://example.com/cat.png", "q1")
        b = await main._describe_image("https://example.com/cat.png", "q2")
    assert a == b == "gato" and client.urls == ["https://example.com/cat.png"]


class _RedirectClient:
    def __init__(self, location):
        self.location = location
        self.urls = []

    def __call__(self, *a, **k):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def stream(self, method, url, **k):
        self.urls.append(url)
        loc = self.location

        class _Resp:
            status_code = 302
            headers = {"location": loc}

        class _Cm:
            async def __aenter__(s):
                return _Resp()

            async def __aexit__(s, *a):
                return False
        return _Cm()


@pytest.mark.asyncio
async def test_redirect_to_a_private_address_is_refused():
    client = _RedirectClient("http://127.0.0.1/secret.png")

    async def addrs(host):
        return ["127.0.0.1"] if host == "127.0.0.1" else ["93.184.216.34"]
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", addrs):
        with pytest.raises(HTTPException) as ei:
            await main._fetch_image_url("http://example.com/start.png")
    assert ei.value.status_code == 400 and "private" in ei.value.detail.lower()
    assert client.urls == ["http://example.com/start.png"]


@pytest.mark.asyncio
async def test_cgnat_tailscale_addresses_are_rejected():
    for host in ("100.64.0.1", "100.100.100.100", "100.101.102.103"):
        with patch.object(main, "_host_addrs", AsyncMock(return_value=[host])):
            with pytest.raises(HTTPException) as ei:
                await main._check_image_url("http://tailnet-peer/x.png")
        assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_malformed_host_is_400_not_500():
    for url in ("http://a..b/x.png", "http://[::1/x.png"):
        with pytest.raises(HTTPException) as ei:
            await main._check_image_url(url)
        assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_three_redirects_are_followed():
    hops = iter(["/b", "/c", "/d"])

    class C(_UrlClient):
        def stream(self, method, url, **k):
            self.urls.append(url)
            nxt = next(hops, None)
            if nxt is None:
                return super().stream(method, url, **k)

            class R:
                status_code = 302
                headers = {"location": nxt}

            class Cm:
                async def __aenter__(s):
                    return R()

                async def __aexit__(s, *a):
                    return False
            return Cm()
    client = C(content=b"IMG")
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])):
        out = await main._fetch_image_url("https://example.com/a")
    assert out.startswith("data:image/png;base64,") and len(set(client.urls)) == 4


@pytest.mark.asyncio
async def test_https_to_http_redirect_is_refused():
    client = _RedirectClient("http://example.com/x.png")
    with patch.object(main.httpx, "AsyncClient", client), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["93.184.216.34"])):
        with pytest.raises(HTTPException) as ei:
            await main._fetch_image_url("https://example.com/start.png")
    assert ei.value.status_code == 400 and "https to http" in ei.value.detail


@pytest.mark.asyncio
async def test_private_url_does_not_start_the_sidecar():
    ens = AsyncMock()
    with patch.object(main, "_ensure_vision_sidecar", ens), \
         patch.object(main, "_host_addrs", AsyncMock(return_value=["127.0.0.1"])):
        with pytest.raises(HTTPException):
            await main._describe_image("http://internal/x.png", "q")
    assert ens.await_count == 0
