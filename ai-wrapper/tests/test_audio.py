"""Unit tests for /v1/audio/* endpoints (mocking podman and httpx)."""

import asyncio
import base64
import io
import json
import struct
import sys
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audio  # noqa: E402
import main  # noqa: E402


def _make_wav_bytes(duration_s: float = 0.1, sr: int = 16000, channels: int = 1) -> bytes:
    nframes = max(1, int(sr * duration_s))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{nframes * channels}h", *([1000] * nframes * channels)))
    return buf.getvalue()


@pytest.fixture(autouse=True)
def reset_audio_state(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDIO_CONFIG_PATH", raising=False)
    monkeypatch.setattr(audio, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(main, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(audio, "AUDIO_ENABLED", True)
    monkeypatch.setattr(audio, "_cpu_tts_started", False)
    monkeypatch.setattr(audio, "_cpu_tts_variant", None)
    monkeypatch.setattr(audio, "_cpu_tts_last_used", None)
    monkeypatch.setattr(audio, "_analyzer_started", False)
    monkeypatch.setattr(audio, "_analyzer_last_used", None)
    monkeypatch.setattr(audio, "_gpu_audio_container_active", False)
    monkeypatch.setattr(audio, "_f5_downloads", {})
    monkeypatch.setattr(audio, "_f5_download_tasks", {})
    monkeypatch.setattr(audio, "_qwen_downloads", {})
    monkeypatch.setattr(audio, "_qwen_download_tasks", {})
    monkeypatch.setattr(audio, "_engine_locks", {})
    monkeypatch.setattr(main, "active_alias", None)
    monkeypatch.setattr(main, "_inflight", 0)
    monkeypatch.setattr(main, "_swapping", False)
    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", True)
    monkeypatch.setattr(main, "API_KEY", "")
    monkeypatch.setattr(main, "VRAM_COOLDOWN_S", 0.0)
    yield


def _mock_async_client(post_handler):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, **kwargs):
            return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", url))

        async def post(self, url, **kwargs):
            return await post_handler(url, kwargs)

    return FakeAsyncClient


def test_audio_disabled_returns_503(monkeypatch):
    monkeypatch.setattr(audio, "AUDIO_ENABLED", False)
    client = TestClient(main.app, raise_server_exceptions=False)

    st = client.get("/v1/audio/status")
    assert st.status_code == 200
    assert st.json()["enabled"] is False

    assert client.get("/v1/audio/voices").status_code == 503
    assert client.post("/v1/audio/voices", json={"wav_b64": "AA=="}).status_code == 503
    assert client.post("/v1/audio/speech", json={"voice": "v1", "input": "hola"}).status_code == 503
    assert client.post("/v1/audio/transcribe", json={"wav_b64": "AA=="}).status_code == 503
    assert client.post("/v1/audio/compare", json={"ref_wav_b64": "AA==", "gen_wav_b64": "AA=="}).status_code == 503


def test_voices_crud_and_ssrf_block(monkeypatch):
    wav_b64 = base64.b64encode(_make_wav_bytes(0.1, sr=16000, channels=2)).decode("ascii")
    client = TestClient(main.app, raise_server_exceptions=False)

    # Create voice with explicit ref_text
    r = client.post(
        "/v1/audio/voices",
        json={"voice_id": "clara", "name": "Clara", "wav_b64": wav_b64, "ref_text": "Hola mundo", "language": "es"},
    )
    assert r.status_code == 201
    meta = r.json()
    assert meta["voice_id"] == "clara"
    assert meta["ref_text"] == "Hola mundo"

    # List voices
    listed = client.get("/v1/audio/voices")
    assert listed.status_code == 200
    assert [v["voice_id"] for v in listed.json()["voices"]] == ["clara"]

    # Get normalized 24kHz mono WAV
    wav_resp = client.get("/v1/audio/voices/clara/audio")
    assert wav_resp.status_code == 200
    assert wav_resp.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000

    # SSRF block on loopback URL
    monkeypatch.setattr(main, "_host_addrs", AsyncMock(return_value=["127.0.0.1"]))
    ssrf_resp = client.post("/v1/audio/voices", json={"voice_id": "evil", "url": "http://127.0.0.1/test.wav"})
    assert ssrf_resp.status_code == 400
    assert "private/loopback" in ssrf_resp.json()["detail"]

    # Delete voice
    del_resp = client.delete("/v1/audio/voices/clara")
    assert del_resp.status_code == 200
    assert client.get("/v1/audio/voices/clara/audio").status_code == 404


def test_voice_auto_transcribe_when_ref_text_omitted(monkeypatch):
    podman_calls = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/transcribe")
        return httpx.Response(
            200,
            json={"text": "texto detectado", "language": "es", "duration_s": 0.1},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        client = TestClient(main.app, raise_server_exceptions=False)
        r = client.post("/v1/audio/voices", json={"voice_id": "auto1", "wav_b64": wav_b64})

    assert r.status_code == 201
    assert r.json()["ref_text"] == "texto detectado"
    assert any("run" in c and audio.AUDIO_ANALYZER_CONTAINER in c for c in podman_calls)


def test_speech_routing_cpu_vs_gpu_and_headers(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")

    podman_calls = []
    gen_wav = _make_wav_bytes(0.2, sr=24000, channels=1)

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            return httpx.Response(
                200,
                content=gen_wav,
                headers={"X-Audio-Duration-S": "0.200", "X-Gen-Time-S": "0.050", "X-RTF": "0.250"},
                request=httpx.Request("POST", url),
            )
        if url.endswith("/compare"):
            return httpx.Response(
                200,
                json={"speaker_similarity": 0.91, "wer": 0.0},
                request=httpx.Request("POST", url),
            )
        if url.endswith("/v1/audio/voices"):
            return httpx.Response(
                200,
                json={"name": kwargs["json"]["name"], "status": "registered"},
                request=httpx.Request("POST", url),
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", "qwen-32b-speed")

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # 1. qwen-tts -> CPU sidecar (no GPU flag, active_alias untouched)
        cpu_resp = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "v1", "input": "hola"},
        )
        assert cpu_resp.status_code == 200
        assert cpu_resp.headers["x-audio-model"] == "qwen-tts"
        assert cpu_resp.headers["x-audio-device"] == "cpu"
        assert cpu_resp.headers["x-audio-duration-s"] == "0.200"
        assert cpu_resp.headers["x-gen-time-s"] == "0.050"
        assert cpu_resp.headers["x-rtf"] == "0.250"
        assert main.active_alias == "qwen-32b-speed"

        cpu_runs = [c for c in podman_calls if c[0] == "run" and audio.AUDIO_CPU_CONTAINER in c]
        assert len(cpu_runs) == 1
        assert "nvidia.com/gpu=all" not in cpu_runs[0]
        assert "--memory" in cpu_runs[0]

        # 2. f5-spanish -> GPU swap (stops llama-engine, starts audio-gpu with GPU, analyze=True)
        gpu_resp = client.post(
            "/v1/audio/speech",
            json={"model": "f5-spanish", "voice": "v1", "input": "hola", "analyze": True},
        )
        assert gpu_resp.status_code == 200
        assert gpu_resp.headers["x-audio-model"] == "f5-spanish"
        assert gpu_resp.headers["x-audio-device"] == "gpu"
        metrics = json.loads(gpu_resp.headers["x-audio-metrics"])
        assert metrics["speaker_similarity"] == 0.91
        assert main.active_alias == "audio:f5-spanish"

        assert any(c[:3] == ("stop", "--ignore", "-t") and main.ENGINE_CONTAINER in c for c in podman_calls)
        gpu_runs = [c for c in podman_calls if c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
        assert len(gpu_runs) == 1
        assert "nvidia.com/gpu=all" in gpu_runs[0]
        assert "label=disable" in gpu_runs[0]
        assert "--memory" in gpu_runs[0]


def test_audio_compare_endpoint(monkeypatch):
    async def fake_podman(*args, timeout=None):
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/compare")
        return httpx.Response(
            200,
            json={
                "ref_duration_s": 1.0,
                "gen_duration_s": 1.1,
                "ref_f0_median_hz": 180.0,
                "ref_f0_std_semitones": 2.1,
                "gen_f0_median_hz": 182.0,
                "gen_f0_std_semitones": 2.0,
                "speaker_similarity": 0.88,
                "wer": 0.0,
                "gen_transcript": "hola mundo",
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        client = TestClient(main.app, raise_server_exceptions=False)
        r = client.post(
            "/v1/audio/compare",
            json={"ref_wav_b64": wav_b64, "gen_wav_b64": wav_b64, "expected_text": "hola mundo"},
        )

    assert r.status_code == 200
    data = r.json()
    assert data["speaker_similarity"] == 0.88
    assert data["wer"] == 0.0


def test_f5_models_list_download_and_delete(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    es_dir = models_root / "f5-spanish"
    es_dir.mkdir(parents=True)
    (es_dir / "model_1250000.safetensors").write_bytes(b"x" * 1024)
    (es_dir / "vocab.txt").write_text("a\nb\n", encoding="utf-8")

    podman_calls = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    class FakeStreamResp:
        def __init__(self, payload: bytes):
            self.status_code = 200
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_bytes(self, chunk_size: int = 1024):
            yield self._payload

    class FakeDownloadClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method, url, **kwargs):
            assert method == "GET"
            if url.endswith("vocab.txt"):
                return FakeStreamResp(b"vocab-data")
            return FakeStreamResp(b"ckpt-data" * 100)

    client = TestClient(main.app, raise_server_exceptions=False)

    # 1. List catalog: es installed (legacy layout without meta.json), others not installed
    listed = client.get("/v1/audio/f5/models")
    assert listed.status_code == 200
    items = {m["lang"]: m for m in listed.json()["models"]}
    assert set(items.keys()) == {"es", "en", "de", "fr", "ja", "ru"}
    assert items["es"]["installed"] is True
    assert items["es"]["dir"] == "f5-spanish"
    assert items["de"]["installed"] is False
    assert items["de"]["downloading"] is False

    # 2. Unknown lang -> 404
    assert client.post("/v1/audio/f5/models/xx/download").status_code == 404

    # 3. Download German pack -> 202, writes ckpt + vocab + meta.json
    with patch.object(audio.httpx, "AsyncClient", FakeDownloadClient):
        dl = client.post("/v1/audio/f5/models/de/download")
        assert dl.status_code == 202
        assert dl.json()["lang"] == "de"

    de_dir = models_root / "f5-de"
    assert (de_dir / "model_420000.safetensors").is_file()
    assert (de_dir / "vocab.txt").read_bytes() == b"vocab-data"
    meta = json.loads((de_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta == {"arch": "F5TTS_Base", "ckpt": "model_420000.safetensors", "vocab": "vocab.txt"}

    listed2 = client.get("/v1/audio/f5/models")
    items2 = {m["lang"]: m for m in listed2.json()["models"]}
    assert items2["de"]["installed"] is True
    assert items2["de"]["downloading"] is False
    assert items2["de"]["error"] is None

    # 4. Delete German pack while audio-gpu is loaded on it -> stops container & removes dir
    monkeypatch.setattr(main, "active_alias", "audio:f5-de")
    monkeypatch.setattr(audio, "_gpu_audio_container_active", True)
    deleted = client.delete("/v1/audio/f5/models/de")
    assert deleted.status_code == 200
    assert not de_dir.exists()
    assert main.active_alias is None
    assert any("stop" in c and audio.AUDIO_GPU_CONTAINER in c for c in podman_calls)
    assert client.delete("/v1/audio/f5/models/de").status_code == 404


def test_f5_tts_language_routing_and_missing_pack_400(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    de_dir = models_root / "f5-de"
    de_dir.mkdir(parents=True)
    (de_dir / "model_420000.safetensors").write_bytes(b"ckpt")
    (de_dir / "vocab.txt").write_text("a\n", encoding="utf-8")
    (de_dir / "meta.json").write_text(
        json.dumps({"arch": "F5TTS_Base", "ckpt": "model_420000.safetensors", "vocab": "vocab.txt"}),
        encoding="utf-8",
    )

    gen_wav = _make_wav_bytes(0.1, sr=24000, channels=1)
    seen_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        seen_payloads.append(kwargs.get("json"))
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.100", "X-Gen-Time-S": "0.020", "X-RTF": "0.200"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "v1", "wav_b64": wav_b64, "ref_text": "hallo"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # Missing pack (fr) -> clear 400
        missing = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "language": "fr", "voice": "v1", "input": "bonjour"},
        )
        assert missing.status_code == 400
        assert "not installed" in missing.json()["detail"]

        # Installed pack (de) -> routes to f5-de
        ok = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "language": "de", "voice": "v1", "input": "hallo welt"},
        )
        assert ok.status_code == 200
        assert ok.headers["x-audio-model"] == "f5-de"
        assert main.active_alias == "audio:f5-de"
        assert seen_payloads[-1]["model"] == "f5-de"


def test_source_lang_auto_maps_to_none(monkeypatch):
    seen_transcribe_langs = []

    async def fake_podman(*args, timeout=None):
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/transcribe")
        seen_transcribe_langs.append(kwargs["json"].get("language"))
        return httpx.Response(
            200,
            json={"text": "bonjour", "language": "fr", "duration_s": 0.1},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        client = TestClient(main.app, raise_server_exceptions=False)
        r1 = client.post(
            "/v1/audio/voices",
            json={"voice_id": "v_auto", "wav_b64": wav_b64, "source_lang": "auto"},
        )
        assert r1.status_code == 201
        assert r1.json()["language"] == "fr"

        r2 = client.post(
            "/v1/audio/transcribe",
            json={"wav_b64": wav_b64, "source_lang": "auto"},
        )
        assert r2.status_code == 200

        r3 = client.post(
            "/v1/audio/transcribe",
            json={"wav_b64": wav_b64, "source_lang": "de"},
        )
        assert r3.status_code == 200

    assert seen_transcribe_langs == [None, None, "de"]


def test_unified_catalog_qwen_and_f5(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    es_dir = models_root / "f5-spanish"
    es_dir.mkdir(parents=True)
    (es_dir / "model_1250000.safetensors").write_bytes(b"x" * 1024)
    (es_dir / "vocab.txt").write_text("a\nb\n", encoding="utf-8")

    podman_calls = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    requested_urls = []

    class FakeStreamResp:
        def __init__(self, payload: bytes):
            self.status_code = 200
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_bytes(self, chunk_size: int = 1024):
            yield self._payload

    class FakeDownloadClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method, url, **kwargs):
            requested_urls.append(url)
            if url.endswith(audio.QWEN_TTS_TOKENIZER):
                return FakeStreamResp(b"tok-gguf")
            return FakeStreamResp(b"qwen-gguf" * 100)

    client = TestClient(main.app, raise_server_exceptions=False)

    # Unknown engine -> 404
    assert client.get("/v1/audio/catalog/unknown").status_code == 404

    # Unified F5 catalog
    f5_cat = client.get("/v1/audio/catalog/f5-tts")
    assert f5_cat.status_code == 200
    assert f5_cat.json()["engine"] == "f5-tts"
    f5_items = {i["id"]: i for i in f5_cat.json()["items"]}
    assert set(f5_items.keys()) == {"es", "en", "de", "fr", "ja", "ru"}
    assert f5_items["es"]["installed"] is True
    assert f5_items["es"]["dir"] == "f5-spanish"
    assert f5_items["de"]["installed"] is False

    # Unified Qwen catalog
    qwen_cat = client.get("/v1/audio/catalog/qwen-tts")
    assert qwen_cat.status_code == 200
    assert qwen_cat.json()["engine"] == "qwen-tts"
    qwen_items = {i["id"]: i for i in qwen_cat.json()["items"]}
    assert set(qwen_items.keys()) == {
        "1.7b-base-q4",
        "1.7b-base-q8",
        "0.6b-base-q4",
        "1.7b-customvoice-q4",
        "0.6b-customvoice-q4",
        "1.7b-voicedesign-q4",
    }
    assert qwen_items["1.7b-base-q4"]["mode"] == "base"
    assert qwen_items["1.7b-base-q4"]["installed"] is False

    # Unknown item -> 404
    assert client.post("/v1/audio/catalog/qwen-tts/nope/download").status_code == 404

    # Download 1.7b-base-q4 -> downloads shared tokenizer + model
    with patch.object(audio.httpx, "AsyncClient", FakeDownloadClient):
        dl1 = client.post("/v1/audio/catalog/qwen-tts/1.7b-base-q4/download")
        assert dl1.status_code == 202
        assert dl1.json()["id"] == "1.7b-base-q4"

        # Download 0.6b-customvoice-q4 -> skips tokenizer since already present
        dl2 = client.post("/v1/audio/catalog/qwen-tts/0.6b-customvoice-q4/download")
        assert dl2.status_code == 202

    qwen_dir = models_root / "qwen-tts"
    assert (qwen_dir / audio.QWEN_TTS_TOKENIZER).read_bytes() == b"tok-gguf"
    assert (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").is_file()
    assert (qwen_dir / "qwen-talker-0.6b-customvoice-Q4_K_M.gguf").is_file()
    tokenizer_urls = [u for u in requested_urls if u.endswith(audio.QWEN_TTS_TOKENIZER)]
    assert len(tokenizer_urls) == 1

    # Delete 1.7b-base-q4 while CPU sidecar is running it -> stops container, removes file, keeps tokenizer
    monkeypatch.setattr(audio, "_cpu_tts_started", True)
    monkeypatch.setattr(audio, "_cpu_tts_variant", "1.7b-base-q4")
    deleted = client.delete("/v1/audio/catalog/qwen-tts/1.7b-base-q4")
    assert deleted.status_code == 200
    assert not (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").exists()
    assert (qwen_dir / audio.QWEN_TTS_TOKENIZER).is_file()
    assert any("stop" in c and audio.AUDIO_CPU_CONTAINER in c for c in podman_calls)
    assert client.delete("/v1/audio/catalog/qwen-tts/1.7b-base-q4").status_code == 404


def test_qwen_tts_variant_selection_and_missing_400(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    gen_wav = _make_wav_bytes(0.1, sr=24000, channels=1)
    podman_calls = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.100", "X-Gen-Time-S": "0.020", "X-RTF": "0.200"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # 1. No qwen-tts models installed -> 400
        missing_any = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "v1", "input": "hola"},
        )
        assert missing_any.status_code == 400
        assert "No installed Qwen3-TTS model" in missing_any.json()["detail"]

        # 2. Explicit variant not installed -> 400
        (qwen_dir / "qwen-talker-0.6b-base-Q4_K_M.gguf").write_bytes(b"gguf-0.6b")
        (qwen_dir / "qwen-talker-1.7b-customvoice-Q4_K_M.gguf").write_bytes(b"gguf-cv")
        missing_var = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "variant": "1.7b-base-q8", "voice": "v1", "input": "hola"},
        )
        assert missing_var.status_code == 400
        assert "not installed" in missing_var.json()["detail"]

        # 3. Variant omitted -> picks first installed matching mode ("base" -> 0.6b-base-q4)
        r_auto = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "v1", "input": "hola"},
        )
        assert r_auto.status_code == 200
        cpu_runs = [c for c in podman_calls if c[0] == "run" and audio.AUDIO_CPU_CONTAINER in c]
        assert len(cpu_runs) == 1
        assert "MODEL_PATH=/models/qwen-tts/qwen-talker-0.6b-base-Q4_K_M.gguf" in cpu_runs[0]

        # 4. Same variant again -> reuses running CPU sidecar
        r_same = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "variant": "0.6b-base-q4", "voice": "v1", "input": "hola"},
        )
        assert r_same.status_code == 200
        cpu_runs = [c for c in podman_calls if c[0] == "run" and audio.AUDIO_CPU_CONTAINER in c]
        assert len(cpu_runs) == 1

        # 5. Different variant -> stops old container and starts new one with new MODEL_PATH
        r_diff = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "variant": "1.7b-customvoice-q4", "voice": "v1", "input": "hola"},
        )
        assert r_diff.status_code == 200
        cpu_runs = [c for c in podman_calls if c[0] == "run" and audio.AUDIO_CPU_CONTAINER in c]
        assert len(cpu_runs) == 2
        assert "MODEL_PATH=/models/qwen-tts/qwen-talker-1.7b-customvoice-Q4_K_M.gguf" in cpu_runs[1]
        assert any("stop" in c and audio.AUDIO_CPU_CONTAINER in c for c in podman_calls)


def test_voice_demo_generate_persist_and_get(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")

    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    captured_inputs = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/voices"):
            return httpx.Response(
                200,
                json={"name": kwargs["json"]["name"], "status": "registered"},
                request=httpx.Request("POST", url),
            )
        assert url.endswith("/v1/audio/speech")
        captured_inputs.append(kwargs["json"]["input"])
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.250", "X-Gen-Time-S": "0.040", "X-RTF": "0.160"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "demo-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    # Before demo generation: metadata has has_demo=False and GET /demo returns 404
    listed_before = client.get("/v1/audio/voices").json()["voices"]
    assert len(listed_before) == 1
    assert listed_before[0]["has_demo"] is False
    assert listed_before[0]["demo_text"] is None
    assert listed_before[0]["demo_model"] is None
    assert listed_before[0]["demo_language"] is None
    assert listed_before[0]["demo_duration_s"] is None
    assert client.get("/v1/audio/voices/demo-v1/demo").status_code == 404

    # Generate demo with blank text -> falls back to DEFAULT_DEMO_TEXT
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        post_resp = client.post(
            "/v1/audio/voices/demo-v1/demo",
            json={"text": "   ", "model": "qwen-tts", "language": "es"},
        )
    assert post_resp.status_code == 200
    meta = post_resp.json()
    assert meta["has_demo"] is True
    assert meta["demo_text"] == audio.DEFAULT_DEMO_TEXT
    assert meta["demo_model"] == "qwen-tts"
    assert meta["demo_language"] == "es"
    assert meta["demo_duration_s"] == 0.25
    assert captured_inputs == [audio.DEFAULT_DEMO_TEXT]
    assert (tmp_path / "voices" / "demo-v1" / "demo.wav").read_bytes() == gen_wav

    # GET /v1/audio/voices reflects persisted demo metadata
    listed_after = client.get("/v1/audio/voices").json()["voices"]
    assert listed_after[0]["has_demo"] is True
    assert listed_after[0]["demo_text"] == audio.DEFAULT_DEMO_TEXT
    assert listed_after[0]["demo_model"] == "qwen-tts"
    assert listed_after[0]["demo_language"] == "es"
    assert listed_after[0]["demo_duration_s"] == 0.25

    # GET /v1/audio/voices/{id}/demo returns 200 audio/wav
    get_resp = client.get("/v1/audio/voices/demo-v1/demo")
    assert get_resp.status_code == 200
    assert get_resp.headers["content-type"] == "audio/wav"
    assert get_resp.content == gen_wav

    # Auth enforcement on demo endpoints
    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", False)
    monkeypatch.setattr(main, "API_KEY", "secret-key")
    assert client.get("/v1/audio/voices/demo-v1/demo").status_code == 401
    assert client.post("/v1/audio/voices/demo-v1/demo", json={}).status_code == 401


def test_create_voice_youtube_url_routes_to_analyzer(monkeypatch):
    yt_wav = _make_wav_bytes(0.2, sr=24000, channels=1)
    yt_b64 = base64.b64encode(yt_wav).decode("ascii")
    analyzer_calls = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        analyzer_calls.append((url, kwargs["json"]))
        if url.endswith("/extract-youtube"):
            return httpx.Response(
                200,
                json={"wav_b64": yt_b64, "duration_s": 0.2},
                request=httpx.Request("POST", url),
            )
        if url.endswith("/transcribe"):
            return httpx.Response(
                200,
                json={"text": "hola mundo", "language": "es", "duration_s": 0.2},
                request=httpx.Request("POST", url),
            )
        raise AssertionError(f"Unexpected POST url: {url}")

    async def fail_fetch_audio_url(url):
        raise AssertionError(f"_fetch_audio_url must not be called for YouTube URLs: {url}")

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(audio, "_fetch_audio_url", fail_fetch_audio_url)

    client = TestClient(main.app, raise_server_exceptions=False)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        resp = client.post(
            "/v1/audio/voices",
            json={
                "voice_id": "yt-v1",
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "start_s": 12.5,
                "duration_s": 8.0,
            },
        )

    assert resp.status_code == 201
    meta = resp.json()
    assert meta["voice_id"] == "yt-v1"
    assert meta["ref_text"] == "hola mundo"
    assert len(analyzer_calls) == 2
    yt_url, yt_payload = analyzer_calls[0]
    assert yt_url.endswith("/extract-youtube")
    assert yt_payload == {
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "start_s": 12.5,
        "duration_s": 8.0,
    }


def test_speech_forwards_instruct_to_qwen_tts(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-customvoice-Q4_K_M.gguf").write_bytes(b"gguf")

    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    captured_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/v1/audio/speech")
        captured_payloads.append(kwargs["json"])
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.250"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "qwen-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "variant": "1.7b-customvoice-q4",
                "mode": "customvoice",
                "voice": "qwen-v1",
                "input": "hola amigo",
                "instruct": "Speak with warm enthusiasm",
            },
        )

    assert resp.status_code == 200
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["instructions"] == "Speak with warm enthusiasm"


def test_adapt_text_neutral_and_chilean(monkeypatch):
    monkeypatch.setattr(main, "active_alias", "qwen3-chat")
    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", False)
    monkeypatch.setattr(main, "API_KEY", "secret-key")

    captured_requests = []

    async def fake_post(url, kwargs):
        captured_requests.append((url, kwargs))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Oye po, vamos al tiro!"}}]},
            request=httpx.Request("POST", url),
        )

    client = TestClient(main.app, raise_server_exceptions=False)

    # Unauthenticated request -> 401
    assert client.post(
        "/v1/audio/adapt-text",
        json={"text": "Hola amigo", "region": "neutral"},
    ).status_code == 401

    auth_headers = {"Authorization": "Bearer secret-key"}

    # Neutral es passthrough (with explicit and omitted language) -> no LLM call
    r_neutral = client.post(
        "/v1/audio/adapt-text",
        headers=auth_headers,
        json={"text": "Hola amigo, vamos ahora.", "language": "es", "region": "neutral"},
    )
    assert r_neutral.status_code == 200
    assert r_neutral.json() == {
        "text": "Hola amigo, vamos ahora.",
        "language": "es",
        "region": "neutral",
        "model": None,
    }
    r_default_lang = client.post(
        "/v1/audio/adapt-text",
        headers=auth_headers,
        json={"text": "Hola amigo, vamos ahora.", "region": "neutral"},
    )
    assert r_default_lang.status_code == 200
    assert r_default_lang.json() == {
        "text": "Hola amigo, vamos ahora.",
        "language": "es",
        "region": "neutral",
        "model": None,
    }
    assert captured_requests == []

    # Chilean Spanish adaptation -> calls local chat completions with forwarded auth
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_cl = client.post(
            "/v1/audio/adapt-text",
            headers=auth_headers,
            json={
                "text": "Oye amigo, vamos ahora.",
                "language": "es",
                "region": "cl",
                "style_note": "casual",
            },
        )
    assert r_cl.status_code == 200
    assert r_cl.json() == {
        "text": "Oye po, vamos al tiro!",
        "language": "es",
        "region": "cl",
        "model": "qwen3-chat",
    }
    assert len(captured_requests) == 1
    req_url, req_kwargs = captured_requests[0]
    assert req_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert req_kwargs["headers"]["Authorization"] == "Bearer secret-key"
    assert req_kwargs["json"]["model"] == "qwen3-chat"
    assert "Spanish" in req_kwargs["json"]["messages"][0]["content"]
    assert "Chile" in req_kwargs["json"]["messages"][0]["content"]
    assert "casual" in req_kwargs["json"]["messages"][0]["content"]


def test_adapt_text_english_us_and_validation(monkeypatch):
    monkeypatch.setattr(main, "active_alias", "qwen3-chat")
    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", True)

    captured_requests = []

    async def fake_post(url, kwargs):
        captured_requests.append((url, kwargs))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Hey buddy, let's head out now!"}}]},
            request=httpx.Request("POST", url),
        )

    client = TestClient(main.app, raise_server_exceptions=False)

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_en = client.post(
            "/v1/audio/adapt-text",
            json={"text": "Hola amigo, vamos ahora.", "language": "en", "region": "en-us"},
        )
    assert r_en.status_code == 200
    assert r_en.json() == {
        "text": "Hey buddy, let's head out now!",
        "language": "en",
        "region": "en-us",
        "model": "qwen3-chat",
    }
    assert len(captured_requests) == 1
    sys_prompt = captured_requests[0][1]["json"]["messages"][0]["content"]
    assert "English" in sys_prompt
    assert "United States" in sys_prompt

    # Neutral es with style_note -> calls LLM instead of passthrough
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_note = client.post(
            "/v1/audio/adapt-text",
            json={
                "text": "Hola amigo.",
                "language": "es",
                "region": "neutral",
                "style_note": "formal",
            },
        )
    assert r_note.status_code == 200
    assert len(captured_requests) == 2

    # Unsupported language / region -> 400
    assert (
        client.post(
            "/v1/audio/adapt-text",
            json={"text": "Hola", "language": "xx", "region": "neutral"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/audio/adapt-text",
            json={"text": "Hola", "language": "es", "region": "zz"},
        ).status_code
        == 400
    )


def test_qwen_tts_customvoice_and_voicedesign_without_recorded_voice(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-customvoice-Q4_K_M.gguf").write_bytes(b"gguf-cv")
    (qwen_dir / "qwen-talker-1.7b-voicedesign-Q4_K_M.gguf").write_bytes(b"gguf-vd")
    (qwen_dir / "qwen-talker-0.6b-base-Q4_K_M.gguf").write_bytes(b"gguf-base")

    gen_wav = _make_wav_bytes(0.2, sr=24000, channels=1)
    captured_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/v1/audio/speech")
        captured_payloads.append(kwargs["json"])
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.200"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # 1. customvoice with preset speaker "vivian" and NO VOICES_DIR entry
        r_cv = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "mode": "customvoice",
                "voice": "vivian",
                "input": "hola mundo",
            },
        )
        assert r_cv.status_code == 200
        assert captured_payloads[-1]["voice"] == "vivian"
        assert "ref_wav_b64" not in captured_payloads[-1]
        assert "ref_text" not in captured_payloads[-1]

        # 2. customvoice with omitted voice defaults to "vivian"
        r_cv_default = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "mode": "customvoice",
                "input": "hola de nuevo",
            },
        )
        assert r_cv_default.status_code == 200
        assert captured_payloads[-1]["voice"] == "vivian"
        assert "ref_wav_b64" not in captured_payloads[-1]

        # 3. voicedesign without instruct -> 400
        r_vd_missing = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "mode": "voicedesign",
                "input": "hola mundo",
            },
        )
        assert r_vd_missing.status_code == 400
        assert "instruct" in r_vd_missing.json()["detail"].lower()

        # 4. voicedesign with instruct and NO VOICES_DIR entry -> 200
        r_vd = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "mode": "voicedesign",
                "input": "hola mundo",
                "instruct": "Warm deep baritone narrator",
            },
        )
        assert r_vd.status_code == 200
        assert captured_payloads[-1]["instructions"] == "Warm deep baritone narrator"
        assert "ref_wav_b64" not in captured_payloads[-1]
        assert "ref_text" not in captured_payloads[-1]

        # 5. base mode without voice -> 400
        r_base_missing_voice = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "mode": "base",
                "input": "hola mundo",
            },
        )
        assert r_base_missing_voice.status_code == 400


def test_transcribe_youtube_url_returns_normalized_wav(monkeypatch):
    yt_wav = _make_wav_bytes(0.2, sr=24000, channels=1)
    yt_b64 = base64.b64encode(yt_wav).decode("ascii")
    calls = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        calls.append((url, kwargs["json"]))
        if url.endswith("/extract-youtube"):
            return httpx.Response(
                200,
                json={"wav_b64": yt_b64, "duration_s": 0.2},
                request=httpx.Request("POST", url),
            )
        if url.endswith("/transcribe"):
            return httpx.Response(
                200,
                json={"text": "hola desde shorts", "language": "es", "duration_s": 0.2},
                request=httpx.Request("POST", url),
            )
        raise AssertionError(f"Unexpected POST url: {url}")

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        resp = client.post(
            "/v1/audio/transcribe",
            json={
                "url": "https://youtube.com/shorts/T2f4R1mTezM?si=IK2-1D5RxfH6bVny",
                "start_s": 0,
                "duration_s": 10,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "hola desde shorts"
    assert body["language"] == "es"
    assert base64.b64decode(body["wav_b64"])
    yt_url, yt_payload = calls[0]
    assert yt_url.endswith("/extract-youtube")
    assert yt_payload["url"] == "https://youtube.com/shorts/T2f4R1mTezM?si=IK2-1D5RxfH6bVny"
    assert yt_payload["start_s"] == 0.0
    assert yt_payload["duration_s"] == 10.0


def test_f5_spanish_uses_f5tts_base_arch_and_checkpoint():
    es = audio.F5_MODEL_CATALOG["es"]
    assert es["repo"] == "jpgallegoar/F5-Spanish"
    assert es["arch"] == "F5TTS_Base"
    assert es["ckpt"] == "model_1200000.safetensors"


def test_qwen_cpu_sidecar_receives_codec_path(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")
    (qwen_dir / "qwen-tokenizer-12hz-Q8_0.gguf").write_bytes(b"codec")
    run_envs = []
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args and args[0] == "run":
            run_envs.append([a for a in args if a.startswith(("MODEL_PATH=", "CODEC_PATH="))])
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(
                200,
                content=_make_wav_bytes(0.2),
                headers={"content-type": "audio/wav", "X-Audio-Duration-S": "0.200"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(200, json={"text": "hola"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "qwen-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "qwen-v1", "input": "hola", "language": "es", "mode": "base", "variant": "1.7b-base-q4"},
        )

    assert r.status_code == 200
    assert run_envs, "qwen sidecar was not started"
    assert "CODEC_PATH=/models/qwen-tts/qwen-tokenizer-12hz-Q8_0.gguf" in run_envs[0]
    assert sent_payloads and sent_payloads[0]["language"] == "spanish"


def test_qwen_language_codes_map_to_codec_names():
    assert audio._qwen_language_name("es") == "spanish"
    assert audio._qwen_language_name("EN") == "english"
    assert audio._qwen_language_name("ja") == "japanese"
    assert audio._qwen_language_name("spanish") == "spanish"
    assert audio._qwen_language_name("auto") == "auto"
    assert audio._qwen_language_name(None) == "auto"


def test_qwen_tts_gpu_device_uses_cuda_image_and_swap(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")
    (qwen_dir / "qwen-tokenizer-12hz-Q8_0.gguf").write_bytes(b"codec")
    podman_calls = []
    gen_wav = _make_wav_bytes(0.2)

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            return httpx.Response(
                200,
                content=gen_wav,
                headers={"content-type": "audio/wav", "X-Audio-Duration-S": "0.200"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(200, json={"text": "hola"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "qwen-gpu-v", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    posted_urls = []

    async def recording_post(url, kwargs):
        posted_urls.append(url)
        return await fake_post(url, kwargs)

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(recording_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "qwen-gpu-v", "input": "hola", "device": "gpu", "mode": "base", "variant": "1.7b-base-q4"},
        )

    assert r.status_code == 200
    assert r.headers["x-audio-device"] == "gpu"
    assert any(u.endswith("/v1/audio/voices") and audio.AUDIO_GPU_CONTAINER in u for u in posted_urls)
    assert main.active_alias == "audio:qwen-tts:1.7b-base-q4"
    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert gpu_runs, "qwen GPU container was not started"
    assert any("localhost/qwen-tts:cuda" in a for a in gpu_runs[0])
    assert audio._image_for_model("qwen-tts", "auto") == audio.QWEN_TTS_IMAGE


def test_qwen_max_new_tokens_is_bounded():
    assert audio._qwen_max_new_tokens("Hola.") == 267
    assert audio._qwen_max_new_tokens("x" * 4000) == 2048
    assert audio._qwen_max_new_tokens("") == 256


def test_audio_engines_endpoint_lists_profiles_and_requires_auth(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")

    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.get("/v1/audio/engines")
    assert r.status_code == 200
    engines = r.json()["engines"]
    assert [e["id"] for e in engines] == ["qwen-tts", "f5-tts", "chatterbox", "cosyvoice", "zonos3", "fish-s2", "seed-vc", "rvc-v2"]
    by_id = {e["id"]: e for e in engines}
    for e in engines:
        assert sorted(e) == ["capabilities", "device", "id", "image", "installed", "label", "modes", "notes"]
        assert e["modes"] == sorted(e["capabilities"])
        assert e["capabilities"] == sorted(e["capabilities"])
    assert by_id["qwen-tts"]["capabilities"] == ["custom_voice", "voice_clone", "voice_design"]
    assert by_id["qwen-tts"]["label"] == "Qwen3-TTS"
    assert by_id["qwen-tts"]["device"] == "cpu"
    assert by_id["qwen-tts"]["image"] == audio.QWEN_TTS_IMAGE
    assert by_id["qwen-tts"]["installed"] is True
    assert by_id["f5-tts"]["capabilities"] == ["voice_clone"]
    assert by_id["f5-tts"]["device"] == "gpu"
    assert by_id["f5-tts"]["image"] == audio.F5_TTS_IMAGE
    assert by_id["f5-tts"]["installed"] is False
    assert by_id["chatterbox"]["label"] == "Chatterbox Multilingual"
    assert by_id["chatterbox"]["image"] == audio.CHATTERBOX_IMAGE
    assert by_id["cosyvoice"]["label"] == "CosyVoice 3"
    assert by_id["fish-s2"]["label"] == "Fish S2-Pro (GGUF)"
    assert by_id["fish-s2"]["image"] == audio.FISH_S2_IMAGE
    assert "s2.cpp" in by_id["fish-s2"]["notes"]
    assert by_id["seed-vc"]["label"] == "Seed-VC (Live)"
    assert by_id["seed-vc"]["image"] == audio.SEED_VC_IMAGE
    assert by_id["seed-vc"]["capabilities"] == ["live_vc"]
    assert by_id["seed-vc"]["modes"] == ["live_vc"]
    assert by_id["seed-vc"]["device"] == "gpu"
    assert by_id["seed-vc"]["installed"] is False
    assert by_id["rvc-v2"]["label"] == "RVC v2 (Trained)"
    assert by_id["rvc-v2"]["image"] == audio.RVC_IMAGE
    assert by_id["rvc-v2"]["capabilities"] == ["live_vc"]
    assert by_id["rvc-v2"]["modes"] == ["live_vc"]
    assert by_id["rvc-v2"]["device"] == "gpu"
    assert by_id["rvc-v2"]["installed"] is False
    for eid in ("chatterbox", "cosyvoice", "fish-s2"):
        assert by_id[eid]["capabilities"] == ["voice_clone"]
        assert by_id[eid]["device"] == "gpu"
        assert by_id[eid]["installed"] is False

    # Deterministic: same response twice
    assert client.get("/v1/audio/engines").json() == r.json()

    monkeypatch.setattr(audio, "AUDIO_ENABLED", False)
    assert client.get("/v1/audio/engines").status_code == 503
    monkeypatch.setattr(audio, "AUDIO_ENABLED", True)

    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", False)
    monkeypatch.setattr(main, "API_KEY", "secret-key")
    assert client.get("/v1/audio/engines").status_code == 401
    ok = client.get("/v1/audio/engines", headers={"Authorization": "Bearer secret-key"})
    assert ok.status_code == 200
    assert "secret-key" not in ok.text


def test_speech_rejects_mode_unsupported_by_engine(monkeypatch):
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "mode-v", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    for model in ("f5-tts", "f5-spanish"):
        r = client.post(
            "/v1/audio/speech",
            json={"model": model, "voice": "mode-v", "input": "hola", "mode": "customvoice"},
        )
        assert r.status_code == 400
        detail = r.json()["detail"]
        assert "'f5-tts'" in detail
        assert "voice_clone" in detail

    r = client.post(
        "/v1/audio/speech",
        json={"model": "chatterbox", "voice": "mode-v", "input": "hola", "mode": "voicedesign"},
    )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "'chatterbox'" in detail
    assert "voice_clone" in detail


def test_qwen_tts_mode_validation_unchanged(monkeypatch, tmp_path):
    client = TestClient(main.app, raise_server_exceptions=False)
    bogus = client.post(
        "/v1/audio/speech",
        json={"model": "qwen-tts", "voice": "vivian", "input": "hola", "mode": "bogus"},
    )
    assert bogus.status_code == 400
    assert "Unsupported qwen-tts mode 'bogus'" in bogus.json()["detail"]

    for mode in ("base", "customvoice", "voicedesign"):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "vivian", "input": "hola", "mode": mode},
        )
        assert r.status_code == 400
        assert f"No installed Qwen3-TTS model for mode {mode!r}" in r.json()["detail"]


def test_concurrent_f5_gpu_requests_are_serialized(monkeypatch, tmp_path):
    import asyncio

    es_dir = tmp_path / "models" / "f5-spanish"
    es_dir.mkdir(parents=True)
    (es_dir / "model_1200000.safetensors").write_bytes(b"ckpt")
    (es_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    gen_wav = _make_wav_bytes(0.1, sr=24000, channels=1)
    state = {"current": 0, "max": 0, "calls": 0}

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        assert url.endswith("/v1/audio/speech")
        state["current"] += 1
        state["calls"] += 1
        state["max"] = max(state["max"], state["current"])
        await asyncio.sleep(0.05)
        state["current"] -= 1
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.100", "X-Gen-Time-S": "0.020", "X-RTF": "0.200"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert TestClient(main.app, raise_server_exceptions=False).post(
        "/v1/audio/voices",
        json={"voice_id": "lock-v", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    real_async_client = httpx.AsyncClient

    async def run_pair():
        transport = httpx.ASGITransport(app=main.app)
        async with real_async_client(transport=transport, base_url="http://test") as ac:
            with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
                body = {"model": "f5-tts", "language": "es", "voice": "lock-v", "input": "hola"}
                return await asyncio.gather(
                    ac.post("/v1/audio/speech", json=body),
                    ac.post("/v1/audio/speech", json=body),
                )

    responses = asyncio.run(run_pair())
    assert [r.status_code for r in responses] == [200, 200]
    for r in responses:
        assert r.headers["x-audio-model"] == "f5-spanish"
        assert r.headers["x-audio-device"] == "gpu"
        assert r.headers["x-rtf"] == "0.200"
    assert state["calls"] == 2
    assert state["max"] == 1
    assert main._inflight == 0


def _new_engine_setup(monkeypatch, tmp_path, *, install_dirs=(), voice_id="ne-v", ref_text="hola mundo"):
    models_root = tmp_path / "models"
    for d in install_dirs:
        (models_root / d).mkdir(parents=True, exist_ok=True)
        (models_root / d / "model.safetensors").write_bytes(b"weights")

    gen_wav = _make_wav_bytes(0.1, sr=24000, channels=1)
    seen = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        seen.append((url, kwargs.get("json")))
        return httpx.Response(
            200,
            content=gen_wav,
            headers={"X-Audio-Duration-S": "0.100", "X-Gen-Time-S": "0.020", "X-RTF": "0.200"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": voice_id, "wav_b64": wav_b64, "ref_text": ref_text},
    ).status_code == 201
    return client, seen, fake_post


def test_chatterbox_missing_model_dir_returns_400(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "chatterbox", "voice": "ne-v", "input": "hola"},
        )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail == "chatterbox model is not installed under /models/chatterbox; download it first"
    assert str(tmp_path) not in detail
    assert seen == []
    assert main.active_alias is None


def test_chatterbox_routes_to_gpu_with_voice_payload(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path, install_dirs=("chatterbox",))
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "chatterbox", "voice": "ne-v", "input": "hola", "language": "es", "speed": 1.2},
        )
    assert r.status_code == 200, r.text
    assert r.headers["x-audio-model"] == "chatterbox"
    assert r.headers["x-audio-device"] == "gpu"
    assert main.active_alias == "audio:chatterbox"
    url, body = seen[-1]
    assert url == f"http://{audio.AUDIO_GPU_CONTAINER}:{audio.AUDIO_PORT}/v1/audio/speech"
    assert body["model"] == "chatterbox"
    assert body["input"] == "hola"
    assert body["ref_wav_b64"]
    assert body["ref_text"] == "hola mundo"
    assert body["language"] == "es"
    assert body["speed"] == 1.2
    for key in ("nfe_step", "cross_fade_duration", "instruct"):
        assert key not in body


def test_chatterbox_requires_voice(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path, install_dirs=("chatterbox",))
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post("/v1/audio/speech", json={"model": "chatterbox", "input": "hola"})
    assert r.status_code == 400
    assert seen == []


def test_cosyvoice_forwards_instruct_only_when_present(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path, install_dirs=("cosyvoice",))
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        with_instr = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "ne-v", "input": "hola", "instruct": "  habla alegre  "},
        )
        assert with_instr.status_code == 200, with_instr.text
        assert seen[-1][1]["instruct"] == "habla alegre"
        without = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "ne-v", "input": "hola"},
        )
        assert without.status_code == 200, without.text
        assert "instruct" not in seen[-1][1]
    assert without.headers["x-audio-model"] == "cosyvoice"
    assert main.active_alias == "audio:cosyvoice"


def test_fish_s2_routes_to_gpu(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path, install_dirs=("fish-s2",))
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "fish-s2", "voice": "ne-v", "input": "hola"},
        )
    assert r.status_code == 200, r.text
    assert r.headers["x-audio-model"] == "fish-s2"
    assert main.active_alias == "audio:fish-s2"
    assert seen[-1][1]["ref_text"] == "hola mundo"
    assert audio._image_for_model("fish-s2") == audio.FISH_S2_IMAGE
    assert audio._image_for_model("chatterbox") == audio.CHATTERBOX_IMAGE
    assert audio._image_for_model("cosyvoice") == audio.COSYVOICE_IMAGE
    assert audio._image_for_model("qwen-tts") == audio.QWEN_TTS_IMAGE
    assert audio._image_for_model("f5-spanish") == audio.F5_TTS_IMAGE


def test_cosyvoice_cpu_device_rejected(monkeypatch, tmp_path):
    assert audio._resolve_device("cosyvoice", "auto") == "gpu"
    with pytest.raises(audio.HTTPException) as exc:
        audio._resolve_device("cosyvoice", "cpu")
    assert exc.value.status_code == 400
    assert exc.value.detail == "cosyvoice runs on GPU only; use device 'auto' or 'gpu'"
    # Preserve: qwen-tts keeps CPU device resolution.
    assert audio._resolve_device("qwen-tts", "auto") == "cpu"
    assert audio._resolve_device("qwen-tts", "cpu") == "cpu"

    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path, install_dirs=("cosyvoice",))
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "ne-v", "input": "hola", "device": "cpu"},
        )
    assert r.status_code == 400
    assert r.json()["detail"] == "cosyvoice runs on GPU only; use device 'auto' or 'gpu'"
    assert seen == []
    assert main.active_alias is None


def test_engines_reports_new_engine_installed_when_dir_has_file(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    (models_root / "chatterbox").mkdir(parents=True)
    (models_root / "chatterbox" / "t3.safetensors").write_bytes(b"w")
    # Only hidden/pycache/empty content does not count as installed.
    (models_root / "cosyvoice" / "__pycache__").mkdir(parents=True)
    (models_root / "cosyvoice" / "__pycache__" / "x.pyc").write_bytes(b"c")
    (models_root / "cosyvoice" / ".hidden").write_bytes(b"h")
    (models_root / "cosyvoice" / "empty.bin").write_bytes(b"")
    client = TestClient(main.app, raise_server_exceptions=False)
    by_id = {e["id"]: e for e in client.get("/v1/audio/engines").json()["engines"]}
    assert by_id["chatterbox"]["installed"] is True
    assert by_id["cosyvoice"]["installed"] is False


def test_zonos3_routes_to_gpu_with_voice_payload(monkeypatch, tmp_path):
    zdir = tmp_path / "models" / "zonos3"
    zdir.mkdir(parents=True)
    (zdir / "config.json").write_text("{}", encoding="utf-8")
    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    podman_calls = []
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(
                200,
                content=gen_wav,
                headers={"X-Audio-Duration-S": "0.250"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(200, json={"text": "hola"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "z-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "zonos3", "voice": "z-v1", "input": "hola", "language": "es"},
        )

    assert r.status_code == 200
    assert r.headers["x-audio-model"] == "zonos3"
    assert main.active_alias == "audio:zonos3"
    body = sent_payloads[0]
    assert body["ref_wav_b64"] and body["ref_text"] == "hola" and body["language"] == "es"
    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert any("localhost/zonos3:gpu" in a for a in gpu_runs[0])


def test_library_config_get_post_and_allowed_roots(monkeypatch, tmp_path):
    cfg_file = tmp_path / ".audio_config.json"
    monkeypatch.setenv("AUDIO_CONFIG_PATH", str(cfg_file))
    client = TestClient(main.app, raise_server_exceptions=False)

    # Default config before any POST
    r0 = client.get("/v1/audio/library/config")
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["library_dir"] is None
    assert d0["voices_dir"] == str(tmp_path / "voices")
    assert d0["clips_dir"] == str(tmp_path / "voices" / "_clips")
    assert "/mnt/nasdisk" in d0["allowed_roots"]
    assert "/var/mnt/nasdisk" in d0["allowed_roots"]
    assert "/models" in d0["allowed_roots"]
    assert str(tmp_path / "voices") in d0["allowed_roots"]

    # Reject relative path, outside allowed roots, and traversal
    assert client.post("/v1/audio/library/config", json={"library_dir": "relative/path"}).status_code == 400
    assert client.post("/v1/audio/library/config", json={"library_dir": str(tmp_path / "outside")}).status_code == 400
    assert client.post("/v1/audio/library/config", json={"library_dir": "/models/../etc"}).status_code == 400

    # Valid path under VOICES_DIR
    nas_sim = tmp_path / "voices" / "nas_sim"
    r1 = client.post("/v1/audio/library/config", json={"library_dir": str(nas_sim)})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["library_dir"] == str(nas_sim)
    assert d1["voices_dir"] == str(nas_sim / "voices")
    assert d1["clips_dir"] == str(nas_sim / "clips")
    assert (nas_sim / "voices").is_dir()
    assert (nas_sim / "clips").is_dir()
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["library_dir"] == str(nas_sim)
    assert audio._voices_root() == nas_sim / "voices"
    assert audio._clips_root() == nas_sim / "clips"


def test_voice_category_create_list_patch_move_and_delete(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_CONFIG_PATH", str(tmp_path / ".audio_config.json"))
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes(0.1, sr=24000, channels=1)).decode("ascii")

    # Create categorized voice and uncategorized voice
    r1 = client.post(
        "/v1/audio/voices",
        json={"voice_id": "vader", "name": "Vader", "category": "Star Wars", "wav_b64": wav_b64, "ref_text": "No"},
    )
    assert r1.status_code == 201, r1.text
    assert r1.json()["category"] == "Star Wars"
    assert (tmp_path / "voices" / "star-wars" / "vader" / "meta.json").is_file()

    r2 = client.post(
        "/v1/audio/voices",
        json={"voice_id": "plain", "name": "Plain", "wav_b64": wav_b64, "ref_text": "Hi"},
    )
    assert r2.status_code == 201
    assert r2.json()["category"] == ""
    assert (tmp_path / "voices" / "plain" / "meta.json").is_file()

    # List all and filter by category
    listed = client.get("/v1/audio/voices").json()["voices"]
    assert sorted(v["voice_id"] for v in listed) == ["plain", "vader"]
    filtered = client.get("/v1/audio/voices?category=Star%20Wars").json()["voices"]
    assert [v["voice_id"] for v in filtered] == ["vader"]

    # Audio retrieval works from category subdir
    assert client.get("/v1/audio/voices/vader/audio").status_code == 200

    # PATCH moves voice to new category and updates name
    p1 = client.patch("/v1/audio/voices/vader", json={"category": "Villains", "name": "Darth Vader"})
    assert p1.status_code == 200, p1.text
    assert p1.json()["category"] == "Villains"
    assert p1.json()["name"] == "Darth Vader"
    assert (tmp_path / "voices" / "villains" / "vader" / "meta.json").is_file()
    assert not (tmp_path / "voices" / "star-wars").exists()

    # PATCH to empty category moves back to root
    p2 = client.patch("/v1/audio/voices/vader", json={"category": ""})
    assert p2.status_code == 200
    assert (tmp_path / "voices" / "vader" / "meta.json").is_file()
    assert not (tmp_path / "voices" / "villains").exists()

    # DELETE works
    assert client.delete("/v1/audio/voices/vader").status_code == 200
    assert client.get("/v1/audio/voices/vader/audio").status_code == 404


def test_clips_crud_and_full_recipe_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_CONFIG_PATH", str(tmp_path / ".audio_config.json"))
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_bytes = _make_wav_bytes(0.2, sr=24000, channels=1)
    wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

    recipe = {
        "name": "Intro Line",
        "category": "Narrator",
        "wav_b64": wav_b64,
        "text": "Bienvenidos al mundo.",
        "model": "qwen-tts",
        "variant": "1.7b-base-q4",
        "mode": "base",
        "device": "cpu",
        "language": "es",
        "region": "ar",
        "instruct": "warm and steady",
        "voice_id": "v1",
        "voice_name": "V1",
        "speaker": "vivian",
        "nfe_step": 32,
        "speed": 1.1,
        "cross_fade_duration": 0.15,
        "metrics": {"speaker_similarity": 0.92, "wer": 0.05},
    }
    created = client.post("/v1/audio/clips", json=recipe)
    assert created.status_code == 201, created.text
    c1 = created.json()
    cid = c1["clip_id"]
    for key in (
        "name", "category", "text", "model", "variant", "mode", "device",
        "language", "region", "instruct", "voice_id", "voice_name", "speaker",
        "nfe_step", "speed", "cross_fade_duration", "metrics",
    ):
        assert c1[key] == recipe[key]
    assert (tmp_path / "voices" / "_clips" / "narrator" / f"{cid}.wav").is_file()
    assert (tmp_path / "voices" / "_clips" / "narrator" / f"{cid}.json").is_file()

    # Uncategorized clip goes under _uncategorized
    c2_resp = client.post("/v1/audio/clips", json={"name": "Scratch", "wav_b64": wav_b64})
    assert c2_resp.status_code == 201
    cid2 = c2_resp.json()["clip_id"]
    assert (tmp_path / "voices" / "_clips" / "_uncategorized" / f"{cid2}.wav").is_file()

    # GET /v1/audio/clips & category filter
    listed = client.get("/v1/audio/clips").json()
    assert len(listed["clips"]) == 2
    assert listed["categories"] == ["Narrator"]
    filtered = client.get("/v1/audio/clips?category=Narrator").json()
    assert [c["clip_id"] for c in filtered["clips"]] == [cid]

    # GET audio
    audio_resp = client.get(f"/v1/audio/clips/{cid}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"] == "audio/wav"
    assert audio_resp.content == wav_bytes

    # PATCH moves category and updates name
    patched = client.patch(f"/v1/audio/clips/{cid}", json={"category": "Hero", "name": "Hero Intro"})
    assert patched.status_code == 200, patched.text
    assert patched.json()["category"] == "Hero"
    assert patched.json()["name"] == "Hero Intro"
    assert (tmp_path / "voices" / "_clips" / "hero" / f"{cid}.wav").is_file()
    assert not (tmp_path / "voices" / "_clips" / "narrator").exists()

    # DELETE removes .wav and .json
    deleted = client.delete(f"/v1/audio/clips/{cid}")
    assert deleted.status_code == 200
    assert not (tmp_path / "voices" / "_clips" / "hero").exists()
    assert client.get(f"/v1/audio/clips/{cid}/audio").status_code == 404


def test_audio_presets_endpoint_and_auth(monkeypatch):
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.get("/v1/audio/presets")
    assert r.status_code == 200
    presets = r.json()["presets"]
    assert [p["id"] for p in presets] == [
        "cosyvoice-emotion",
        "f5-latam",
        "qwen-multilingual",
        "chatterbox-expressive",
        "zonos3-hq",
        "fish-s2-gguf",
    ]
    by_id = {p["id"]: p for p in presets}
    assert by_id["cosyvoice-emotion"]["model"] == "cosyvoice"
    assert by_id["cosyvoice-emotion"]["instruct"] == "Habla con mucha alegría y energía."
    assert by_id["f5-latam"]["nfe_step"] == 24
    assert by_id["f5-latam"]["cfg_strength"] == 2.0
    assert by_id["qwen-multilingual"]["device"] == "cpu"
    assert by_id["qwen-multilingual"]["variant"] == "1.7b-base-q4"
    assert by_id["chatterbox-expressive"]["exaggeration"] == 0.75
    assert by_id["chatterbox-expressive"]["cfg_weight"] == 0.5
    assert by_id["zonos3-hq"]["model"] == "zonos3"
    assert by_id["fish-s2-gguf"]["model"] == "fish-s2"
    assert by_id["fish-s2-gguf"]["temperature"] == 0.7

    monkeypatch.setattr(audio, "AUDIO_ENABLED", False)
    assert client.get("/v1/audio/presets").status_code == 503
    monkeypatch.setattr(audio, "AUDIO_ENABLED", True)

    monkeypatch.setattr(main, "ALLOW_ANONYMOUS", False)
    monkeypatch.setattr(main, "API_KEY", "secret-key")
    assert client.get("/v1/audio/presets").status_code == 401
    assert client.get("/v1/audio/presets", headers={"Authorization": "Bearer secret-key"}).status_code == 200


def test_fish_s2_routes_to_gpu_with_voice_and_sampling_params(monkeypatch, tmp_path):
    fdir = tmp_path / "models" / "fish-s2"
    fdir.mkdir(parents=True)
    (fdir / "model.gguf").write_bytes(b"gguf")
    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    podman_calls = []
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(
                200,
                content=gen_wav,
                headers={"X-Audio-Duration-S": "0.250"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(200, json={"text": "hola"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "s2-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={
                "model": "fish-s2",
                "voice": "s2-v1",
                "input": "hola",
                "language": "es",
                "temperature": 0.7,
                "top_p": 0.85,
            },
        )

    assert r.status_code == 200
    assert r.headers["x-audio-model"] == "fish-s2"
    assert main.active_alias == "audio:fish-s2"
    body = sent_payloads[0]
    assert body["ref_wav_b64"] and body["ref_text"] == "hola" and body["language"] == "es"
    assert body["temperature"] == 0.7
    assert body["top_p"] == 0.85
    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert any("localhost/fish-s2:gpu" in a for a in gpu_runs[0])


def test_speech_forwards_advanced_params_per_engine(monkeypatch, tmp_path):
    # Install f5-spanish, chatterbox, and qwen-tts weights
    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    cb_dir = tmp_path / "models" / "chatterbox"
    cb_dir.mkdir(parents=True)
    (cb_dir / "t3.safetensors").write_bytes(b"w")

    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "qwen-talker-1.7b-base-Q4_K_M.gguf").write_bytes(b"gguf")
    (qwen_dir / audio.QWEN_TTS_TOKENIZER).write_bytes(b"tok")

    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(200, content=gen_wav, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "adv-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # 1. f5-tts forwards cfg_strength, ignores chatterbox/qwen params
        r1 = client.post(
            "/v1/audio/speech",
            json={
                "model": "f5-tts",
                "voice": "adv-v1",
                "input": "hola",
                "cfg_strength": 2.5,
                "exaggeration": 1.0,
                "temperature": 0.8,
            },
        )
        assert r1.status_code == 200
        assert sent_payloads[-1]["cfg_strength"] == 2.5
        assert "exaggeration" not in sent_payloads[-1]
        assert "temperature" not in sent_payloads[-1]

        # 2. chatterbox forwards exaggeration, cfg_weight, temperature
        r2 = client.post(
            "/v1/audio/speech",
            json={
                "model": "chatterbox",
                "voice": "adv-v1",
                "input": "hola",
                "exaggeration": 0.75,
                "cfg_weight": 0.5,
                "temperature": 0.9,
                "cfg_strength": 2.5,
                "top_p": 0.9,
            },
        )
        assert r2.status_code == 200
        assert sent_payloads[-1]["exaggeration"] == 0.75
        assert sent_payloads[-1]["cfg_weight"] == 0.5
        assert sent_payloads[-1]["temperature"] == 0.9
        assert "cfg_strength" not in sent_payloads[-1]
        assert "top_p" not in sent_payloads[-1]

        # 3. qwen-tts forwards temperature, top_p
        r3 = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen-tts",
                "device": "cpu",
                "variant": "1.7b-base-q4",
                "voice": "adv-v1",
                "input": "hola",
                "temperature": 0.6,
                "top_p": 0.8,
                "exaggeration": 0.5,
            },
        )
        assert r3.status_code == 200
        assert sent_payloads[-1]["temperature"] == 0.6
        assert sent_payloads[-1]["top_p"] == 0.8
        assert "exaggeration" not in sent_payloads[-1]

    # Out-of-bounds validation returns 422
    assert client.post(
        "/v1/audio/speech",
        json={"model": "f5-tts", "voice": "adv-v1", "input": "hola", "cfg_strength": 10.0},
    ).status_code == 422
    assert client.post(
        "/v1/audio/speech",
        json={"model": "chatterbox", "voice": "adv-v1", "input": "hola", "cfg_weight": 1.5},
    ).status_code == 422


def test_f5_use_ref_text_false_sends_empty_ref_text(monkeypatch, tmp_path):
    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(200, content=gen_wav, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "f5-reftext-v1", "wav_b64": wav_b64, "ref_text": "hola mundo"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_omit = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "voice": "f5-reftext-v1", "input": "prueba", "use_ref_text": False},
        )
        assert r_omit.status_code == 200
        assert sent_payloads[-1]["ref_text"] == ""

        r_default = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "voice": "f5-reftext-v1", "input": "prueba"},
        )
        assert r_default.status_code == 200
        assert sent_payloads[-1]["ref_text"] == "hola mundo"


def test_zonos3_forwards_seed(monkeypatch, tmp_path):
    zdir = tmp_path / "models" / "zonos3"
    zdir.mkdir(parents=True)
    (zdir / "config.json").write_text("{}", encoding="utf-8")

    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    gen_wav = _make_wav_bytes(0.25, sr=24000, channels=1)
    sent_payloads = []

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    async def fake_post(url, kwargs):
        if url.endswith("/v1/audio/speech"):
            sent_payloads.append(kwargs["json"])
            return httpx.Response(200, content=gen_wav, request=httpx.Request("POST", url))
        return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "z-seed-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_z = client.post(
            "/v1/audio/speech",
            json={"model": "zonos3", "voice": "z-seed-v1", "input": "hola", "seed": 42},
        )
        assert r_z.status_code == 200
        assert sent_payloads[-1]["seed"] == 42

        r_f5 = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "voice": "z-seed-v1", "input": "hola", "seed": 42},
        )
        assert r_f5.status_code == 200
        assert "seed" not in sent_payloads[-1]


def test_f5_cpu_device_rejected(monkeypatch, tmp_path):
    assert audio._resolve_device("f5-spanish", "auto") == "gpu"
    with pytest.raises(audio.HTTPException) as exc:
        audio._resolve_device("f5-spanish", "cpu")
    assert exc.value.status_code == 400
    assert exc.value.detail == "f5-spanish runs on GPU only; use device 'auto' or 'gpu'"

    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    client, seen, fake_post = _new_engine_setup(monkeypatch, tmp_path)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "voice": "ne-v", "input": "hola", "device": "cpu"},
        )
    assert r.status_code == 400
    assert r.json()["detail"] == "f5-spanish runs on GPU only; use device 'auto' or 'gpu'"
    assert seen == []
    assert main.active_alias is None


def test_patch_voice_saves_and_returns_best_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "_podman_exec", lambda *a, **kw: (0, "", ""))
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")

    created = client.post(
        "/v1/audio/voices",
        json={"voice_id": "bp-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    )
    assert created.status_code == 201
    assert created.json()["best_profile"] is None

    profile = {
        "model": "f5-tts",
        "language": "es",
        "params": {"nfe_step": 48, "cfg_strength": 1.5},
        "score": 0.89,
        "passed": True,
    }
    patched = client.patch("/v1/audio/voices/bp-v1", json={"best_profile": profile})
    assert patched.status_code == 200
    assert patched.json()["best_profile"] == profile

    listed = client.get("/v1/audio/voices")
    assert listed.status_code == 200
    match = [v for v in listed.json()["voices"] if v["voice_id"] == "bp-v1"]
    assert len(match) == 1
    assert match[0]["best_profile"] == profile


def test_auto_tune_stops_early_on_passing_attempt(monkeypatch, tmp_path):
    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    attempt_wavs = [
        _make_wav_bytes(duration_s=0.10),
        _make_wav_bytes(duration_s=0.20),
        _make_wav_bytes(duration_s=0.30),
    ]
    compare_results = [
        {
            "speaker_similarity": 0.70,
            "wer": 0.10,
            "ref_f0_median_hz": 180.0,
            "gen_f0_median_hz": 180.0,
        },
        {
            "speaker_similarity": 0.90,
            "wer": 0.05,
            "ref_f0_median_hz": 180.0,
            "gen_f0_median_hz": 182.0,
        },
        {
            "speaker_similarity": 0.95,
            "wer": 0.01,
            "ref_f0_median_hz": 180.0,
            "gen_f0_median_hz": 180.0,
        },
    ]
    synth_calls: list[dict] = []
    compare_idx = 0

    async def fake_post(url, kwargs):
        nonlocal compare_idx
        if url.endswith("/v1/audio/speech"):
            idx = len(synth_calls)
            synth_calls.append(kwargs["json"])
            return httpx.Response(200, content=attempt_wavs[idx], request=httpx.Request("POST", url))
        if url.endswith("/compare"):
            res = compare_results[compare_idx]
            compare_idx += 1
            return httpx.Response(200, json=res, request=httpx.Request("POST", url))
        raise AssertionError(f"Unexpected URL: {url}")

    client = TestClient(main.app, raise_server_exceptions=True)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "at-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/auto-tune",
            json={
                "voice": "at-v1",
                "input": "hola mundo",
                "model": "f5-tts",
                "max_attempts": 3,
                "save_profile": False,
            },
        )

    assert r.status_code == 200
    data = r.json()
    assert data["passed"] is True
    assert data["attempts_run"] == 2
    assert data["best_attempt_index"] == 1
    assert data["best_params"] == audio.AUTO_TUNE_CANDIDATES["f5-tts"][1]
    assert len(data["history"]) == 2
    assert base64.b64decode(data["wav_b64"]) == attempt_wavs[1]

    voices = client.get("/v1/audio/voices").json()["voices"]
    v = [item for item in voices if item["voice_id"] == "at-v1"][0]
    assert v["best_profile"] is None


def test_auto_tune_picks_highest_score_and_persists_profile(monkeypatch, tmp_path):
    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"w")
    (f5_dir / "vocab.txt").write_text("a\n", encoding="utf-8")

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "_host_mem_total_mib", lambda: 16384)
    monkeypatch.setattr(main, "active_alias", None)

    attempt_wavs = [
        _make_wav_bytes(duration_s=0.10),
        _make_wav_bytes(duration_s=0.20),
        _make_wav_bytes(duration_s=0.30),
    ]
    compare_results = [
        {"speaker_similarity": 0.70, "wer": 0.10, "ref_f0_median_hz": 180.0, "gen_f0_median_hz": 180.0},
        {"speaker_similarity": 0.82, "wer": 0.04, "ref_f0_median_hz": 180.0, "gen_f0_median_hz": 180.0},
        {"speaker_similarity": 0.80, "wer": 0.20, "ref_f0_median_hz": 180.0, "gen_f0_median_hz": 180.0},
    ]
    synth_idx = 0
    compare_idx = 0

    async def fake_post(url, kwargs):
        nonlocal synth_idx, compare_idx
        if url.endswith("/v1/audio/speech"):
            wav = attempt_wavs[synth_idx]
            synth_idx += 1
            return httpx.Response(200, content=wav, request=httpx.Request("POST", url))
        if url.endswith("/compare"):
            res = compare_results[compare_idx]
            compare_idx += 1
            return httpx.Response(200, json=res, request=httpx.Request("POST", url))
        raise AssertionError(f"Unexpected URL: {url}")

    client = TestClient(main.app, raise_server_exceptions=True)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    assert client.post(
        "/v1/audio/voices",
        json={"voice_id": "at-v2", "wav_b64": wav_b64, "ref_text": "hola"},
    ).status_code == 201

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r = client.post(
            "/v1/audio/auto-tune",
            json={
                "voice": "at-v2",
                "input": "hola mundo",
                "model": "f5-tts",
                "min_similarity": 0.95,
                "save_profile": True,
            },
        )

    assert r.status_code == 200
    data = r.json()
    assert data["passed"] is False
    assert data["attempts_run"] == 3
    assert data["best_attempt_index"] == 1
    assert data["best_params"] == audio.AUTO_TUNE_CANDIDATES["f5-tts"][1]
    assert len(data["history"]) == 3
    assert base64.b64decode(data["wav_b64"]) == attempt_wavs[1]

    voices = client.get("/v1/audio/voices").json()["voices"]
    v = [item for item in voices if item["voice_id"] == "at-v2"][0]
    assert v["best_profile"] is not None
    assert v["best_profile"]["model"] == "f5-tts"
    assert v["best_profile"]["params"] == audio.AUTO_TUNE_CANDIDATES["f5-tts"][1]
    assert v["best_profile"]["passed"] is False


def test_seed_vc_device_image_and_installed(monkeypatch, tmp_path):
    assert audio._resolve_device("seed-vc", "auto") == "gpu"
    assert audio._resolve_device("seed-vc", "gpu") == "gpu"
    with pytest.raises(audio.HTTPException) as exc:
        audio._resolve_device("seed-vc", "cpu")
    assert exc.value.status_code == 400
    assert exc.value.detail == "seed-vc runs on GPU only; use device 'auto' or 'gpu'"
    assert audio._image_for_model("seed-vc") == audio.SEED_VC_IMAGE
    assert audio._engine_installed("seed-vc") is False

    seed_dir = tmp_path / "models" / "seed-vc"
    seed_dir.mkdir(parents=True)
    (seed_dir / "DiT_seed_v2.pth").write_bytes(b"weights")
    assert audio._engine_installed("seed-vc") is True


def test_live_ws_rejects_missing_or_invalid_voice_and_engine(monkeypatch, tmp_path):
    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    client = TestClient(main.app, raise_server_exceptions=False)

    with client.websocket_connect("/v1/audio/live") as ws:
        ws.send_text(json.dumps({"engine": "seed-vc"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "voice_id" in err["detail"]

    with client.websocket_connect("/v1/audio/live") as ws:
        ws.send_text(json.dumps({"engine": "seed-vc", "voice_id": "nonexistent-v"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "nonexistent-v" in err["detail"]

    with client.websocket_connect("/v1/audio/live") as ws:
        ws.send_text(json.dumps({"engine": "f5-tts", "voice_id": "any"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "Unsupported live_vc engine" in err["detail"]

    assert podman_calls == []


def test_live_ws_swaps_gpu_and_relays_seed_vc(monkeypatch, tmp_path):
    voice_dir = tmp_path / "voices" / "live-v1"
    voice_dir.mkdir(parents=True)
    ref_wav = _make_wav_bytes()
    (voice_dir / "ref.wav").write_bytes(ref_wav)

    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(main, "active_alias", "some-llm")

    class _FakeUpstreamWS:
        def __init__(self, url: str) -> None:
            self.url = url
            self.sent: list[Any] = []
            self._incoming: asyncio.Queue[Any] = asyncio.Queue()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, data: Any) -> None:
            self.sent.append(data)
            if isinstance(data, bytes):
                await self._incoming.put(b"\x01\x02\x03\x04")
                await self._incoming.put(
                    json.dumps({"type": "metrics", "latency_ms": 42.5, "rtf": 0.17, "samples": 2})
                )
            elif isinstance(data, str):
                parsed = json.loads(data)
                if parsed.get("type") == "flush":
                    await self._incoming.put(json.dumps({"type": "flushed"}))
                    await self._incoming.put(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self._incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    created_upstream: list[_FakeUpstreamWS] = []

    def fake_ws_connect(url: str, **kwargs):
        ws = _FakeUpstreamWS(url)
        created_upstream.append(ws)
        return ws

    monkeypatch.setattr(audio.websockets, "connect", fake_ws_connect)

    async def fake_post(url, kwargs):
        raise AssertionError(f"Unexpected POST: {url}")

    client = TestClient(main.app, raise_server_exceptions=True)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        with client.websocket_connect("/v1/audio/live") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "voice_id": "live-v1",
                        "engine": "seed-vc",
                        "f0_condition": True,
                        "pitch_shift": 2.0,
                        "diffusion_steps": 12,
                        "inference_cfg_rate": 0.65,
                        "sample_rate": 16000,
                    }
                )
            )
            pcm_in = b"\x10\x00\x20\x00"
            ws.send_bytes(pcm_in)
            assert ws.receive_bytes() == b"\x01\x02\x03\x04"
            metrics = json.loads(ws.receive_text())
            assert metrics == {"type": "metrics", "latency_ms": 42.5, "rtf": 0.17, "samples": 2}
            ws.send_text(json.dumps({"type": "flush"}))
            flushed = json.loads(ws.receive_text())
            assert flushed == {"type": "flushed"}

    assert main.active_alias == "audio:seed-vc"
    assert main._inflight == 0
    assert main._engine_idle_since is not None
    assert audio._gpu_audio_container_active is True

    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert len(gpu_runs) == 1
    run_cmd = gpu_runs[0]
    assert "nvidia.com/gpu=all" in run_cmd
    assert audio.SEED_VC_IMAGE in run_cmd
    assert any(":/models:ro,z" in arg for arg in run_cmd)

    assert len(created_upstream) == 1
    upstream = created_upstream[0]
    assert upstream.url == f"ws://{audio.AUDIO_GPU_CONTAINER}:{audio.AUDIO_PORT}/ws/live"
    handshake = json.loads(upstream.sent[0])
    assert handshake["ref_audio_b64"] == base64.b64encode(ref_wav).decode("ascii")
    assert handshake["f0_condition"] is True
    assert handshake["pitch_shift"] == 2.0
    assert handshake["diffusion_steps"] == 12
    assert handshake["inference_cfg_rate"] == 0.65
    assert handshake["sample_rate"] == 16000
    assert upstream.sent[1] == b"\x10\x00\x20\x00"
    assert json.loads(upstream.sent[2]) == {"type": "flush"}


def test_voice_rvc_ready_flag(monkeypatch, tmp_path):
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    r = client.post(
        "/v1/audio/voices",
        json={"voice_id": "rvc-flag-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    )
    assert r.status_code == 201
    assert r.json()["rvc_ready"] is False

    listed = client.get("/v1/audio/voices").json()["voices"]
    assert listed[0]["rvc_ready"] is False

    rvc_dir = tmp_path / "voices" / "rvc-flag-v1" / "rvc"
    rvc_dir.mkdir(parents=True)
    (rvc_dir / "model.pth").write_bytes(b"pth")

    listed_after = client.get("/v1/audio/voices").json()["voices"]
    assert listed_after[0]["rvc_ready"] is True


def test_live_ws_rvc_v2_requires_trained_model_and_relays(monkeypatch, tmp_path):
    voice_dir = tmp_path / "voices" / "rvc-v1"
    voice_dir.mkdir(parents=True)
    (voice_dir / "ref.wav").write_bytes(_make_wav_bytes())

    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    client = TestClient(main.app, raise_server_exceptions=True)

    # Untrained voice -> error frame, no podman calls
    with client.websocket_connect("/v1/audio/live") as ws:
        ws.send_text(json.dumps({"engine": "rvc-v2", "voice_id": "rvc-v1"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "not been trained" in err["detail"]
    assert podman_calls == []

    # Train artifacts present -> relays to RVC_IMAGE with /voices mount
    rvc_dir = voice_dir / "rvc"
    rvc_dir.mkdir()
    (rvc_dir / "model.pth").write_bytes(b"pth")
    (rvc_dir / "added.index").write_bytes(b"idx")

    class _FakeUpstreamWS:
        def __init__(self, url: str) -> None:
            self.url = url
            self.sent: list[Any] = []
            self._incoming: asyncio.Queue[Any] = asyncio.Queue()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, data: Any) -> None:
            self.sent.append(data)
            if isinstance(data, bytes):
                await self._incoming.put(b"\x05\x06\x07\x08")
                await self._incoming.put(
                    json.dumps({"type": "metrics", "latency_ms": 18.2, "rtf": 0.15, "samples": 2})
                )
            elif isinstance(data, str) and json.loads(data).get("type") == "flush":
                await self._incoming.put(json.dumps({"type": "flushed"}))
                await self._incoming.put(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self._incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    created_upstream: list[_FakeUpstreamWS] = []
    monkeypatch.setattr(audio.websockets, "connect", lambda url, **kw: created_upstream.append(_FakeUpstreamWS(url)) or created_upstream[-1])

    async def fake_post(url, kwargs):
        raise AssertionError(f"Unexpected POST: {url}")

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        with client.websocket_connect("/v1/audio/live") as ws:
            ws.send_text(
                json.dumps(
                    {
                        "engine": "rvc-v2",
                        "voice_id": "rvc-v1",
                        "pitch_shift": -2.0,
                        "index_rate": 0.65,
                        "protect": 0.33,
                        "f0_method": "fcpe",
                        "sample_rate": 16000,
                    }
                )
            )
            ws.send_bytes(b"\x10\x00\x20\x00")
            assert ws.receive_bytes() == b"\x05\x06\x07\x08"
            metrics = json.loads(ws.receive_text())
            assert metrics["latency_ms"] == 18.2
            ws.send_text(json.dumps({"type": "flush"}))
            assert json.loads(ws.receive_text()) == {"type": "flushed"}

    assert main.active_alias == "audio:rvc-v2"
    assert main._inflight == 0
    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert len(gpu_runs) == 1
    assert audio.RVC_IMAGE in gpu_runs[0]
    assert any(a.endswith(":/voices:rw,z") for a in gpu_runs[0])
    handshake = json.loads(created_upstream[0].sent[0])
    assert handshake["model_path"] == "/voices/rvc-v1/rvc/model.pth"
    assert handshake["index_path"] == "/voices/rvc-v1/rvc/added.index"
    assert handshake["protect"] == 0.33
    assert handshake["index_rate"] == 0.65
    assert handshake["f0_method"] == "fcpe"


def test_rvc_train_endpoints_lifecycle_and_cancel(monkeypatch, tmp_path):
    voice_dir = tmp_path / "voices" / "train-v1"
    voice_dir.mkdir(parents=True)
    (voice_dir / "ref.wav").write_bytes(_make_wav_bytes())

    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    state = {"status": "running", "stage": "training", "epoch": 10, "total_epochs": 50}
    posted_payloads: list[dict] = []

    async def fake_post(url, kwargs):
        posted_payloads.append(kwargs["json"])
        return httpx.Response(
            202,
            json={
                "job_id": "job-123",
                "voice_id": "train-v1",
                "status": "queued",
                "stage": "queued",
                "epoch": 0,
                "total_epochs": 50,
                "loss": None,
                "eta_seconds": None,
                "progress_pct": 0.0,
                "model_path": None,
                "index_path": None,
                "error": None,
            },
            request=httpx.Request("POST", url),
        )

    async def fake_get(url, kwargs):
        return httpx.Response(
            200,
            json={
                "job_id": "job-123",
                "voice_id": "train-v1",
                "status": state["status"],
                "stage": state["stage"],
                "epoch": state["epoch"],
                "total_epochs": state["total_epochs"],
                "loss": 0.05,
                "eta_seconds": 0.0 if state["status"] == "completed" else 12.0,
                "progress_pct": 100.0 if state["status"] == "completed" else 20.0,
                "model_path": "/voices/train-v1/rvc/model.pth" if state["status"] == "completed" else None,
                "index_path": "/voices/train-v1/rvc/added.index" if state["status"] == "completed" else None,
                "error": None,
            },
            request=httpx.Request("GET", url),
        )

    async def fake_delete(url, kwargs):
        state["status"] = "cancelled"
        state["stage"] = "cancelled"
        return httpx.Response(
            200,
            json={"job_id": "job-123", "voice_id": "train-v1", "status": "cancelled", "stage": "cancelled"},
            request=httpx.Request("DELETE", url),
        )

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, **kwargs):
            return await fake_post(url, kwargs)

        async def get(self, url, **kwargs):
            return await fake_get(url, kwargs)

        async def delete(self, url, **kwargs):
            return await fake_delete(url, kwargs)

    client = TestClient(main.app, raise_server_exceptions=False)
    assert client.post("/v1/audio/train", json={"voice_id": "train-v1", "engine": "f5-tts"}).status_code == 400
    assert client.post("/v1/audio/train", json={"voice_id": "missing-v"}).status_code == 404
    assert client.get("/v1/audio/train/unknown").status_code == 404

    with patch.object(audio.httpx, "AsyncClient", _MockAsyncClient):
        r = client.post(
            "/v1/audio/train",
            json={"voice_id": "train-v1", "engine": "rvc-v2", "epochs": 50, "batch_size": 4},
        )
        assert r.status_code == 202
        assert r.json()["job_id"] == "job-123"
        assert main.active_alias == "audio:rvc-train"
        assert main._inflight == 1
        assert posted_payloads[0]["input_wavs"] == ["/voices/train-v1/ref.wav"]
        assert posted_payloads[0]["output_dir"] == "/voices/train-v1/rvc"

        g1 = client.get("/v1/audio/train/job-123")
        assert g1.status_code == 200
        assert g1.json()["status"] == "running"
        assert main._inflight == 1

        state["status"] = "completed"
        state["stage"] = "completed"
        state["epoch"] = 50
        g2 = client.get("/v1/audio/train/job-123")
        assert g2.status_code == 200
        assert g2.json()["status"] == "completed"
        assert g2.json()["model_path"] == str(voice_dir / "rvc" / "model.pth")
        assert g2.json()["index_path"] == str(voice_dir / "rvc" / "added.index")
        assert main._inflight == 0

        # Test DELETE cancellation releases GPU as well
        r2 = client.post("/v1/audio/train", json={"voice_id": "train-v1", "engine": "rvc-v2"})
        assert r2.status_code == 202
        assert main._inflight == 1
        d1 = client.delete("/v1/audio/train/job-123")
        assert d1.status_code == 200
        assert d1.json()["status"] == "cancelled"
        assert main._inflight == 0


def test_voice_lora_ready_flags(monkeypatch, tmp_path):
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    r = client.post(
        "/v1/audio/voices",
        json={"voice_id": "lora-flag-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    )
    assert r.status_code == 201
    assert r.json()["cosyvoice_lora_ready"] is False
    assert r.json()["f5_lora_ready"] is False

    cosy_dir = tmp_path / "voices" / "lora-flag-v1" / "cosyvoice"
    cosy_dir.mkdir(parents=True)
    (cosy_dir / "adapter.pt").write_bytes(b"pt")

    f5_dir = tmp_path / "voices" / "lora-flag-v1" / "f5-tts"
    f5_dir.mkdir(parents=True)
    (f5_dir / "adapter.pt").write_bytes(b"pt")

    listed = client.get("/v1/audio/voices").json()["voices"]
    assert listed[0]["cosyvoice_lora_ready"] is True
    assert listed[0]["f5_lora_ready"] is True


def test_tts_lora_train_requires_ref_text_and_routes_jobs(monkeypatch, tmp_path):
    v_no_text = tmp_path / "voices" / "no-text-v"
    v_no_text.mkdir(parents=True)
    (v_no_text / "ref.wav").write_bytes(_make_wav_bytes())
    (v_no_text / "meta.json").write_text(json.dumps({"voice_id": "no-text-v", "ref_text": ""}), encoding="utf-8")

    v_ok = tmp_path / "voices" / "lora-ok-v"
    v_ok.mkdir(parents=True)
    (v_ok / "ref.wav").write_bytes(_make_wav_bytes())
    (v_ok / "meta.json").write_text(
        json.dumps({"voice_id": "lora-ok-v", "ref_text": "texto de prueba"}),
        encoding="utf-8",
    )

    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    posted: list[tuple[str, dict]] = []
    job_counter = {"n": 0}
    job_states: dict[str, dict] = {}

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, **kwargs):
            job_counter["n"] += 1
            jid = f"lora-job-{job_counter['n']}"
            payload = kwargs["json"]
            posted.append((url, payload))
            job_states[jid] = {
                "job_id": jid,
                "voice_id": payload["voice_id"],
                "status": "running",
                "stage": "training",
                "epoch": 1,
                "total_epochs": payload["epochs"],
                "loss": 0.05,
                "eta_seconds": 1.0,
                "progress_pct": 50.0,
                "adapter_path": None,
                "error": None,
            }
            return httpx.Response(202, json=job_states[jid], request=httpx.Request("POST", url))

        async def get(self, url, **kwargs):
            if url.endswith("/health"):
                return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", url))
            jid = url.rsplit("/", 1)[-1]
            return httpx.Response(200, json=job_states[jid], request=httpx.Request("GET", url))

        async def delete(self, url, **kwargs):
            jid = url.rsplit("/", 1)[-1]
            job_states[jid]["status"] = "cancelled"
            job_states[jid]["stage"] = "cancelled"
            return httpx.Response(200, json=job_states[jid], request=httpx.Request("DELETE", url))

    client = TestClient(main.app, raise_server_exceptions=False)

    # Missing ref_text -> 400
    assert client.post(
        "/v1/audio/train",
        json={"voice_ids": ["no-text-v"], "engine": "cosyvoice-lora"},
    ).status_code == 400
    assert client.post(
        "/v1/audio/train",
        json={"voice_ids": ["no-text-v"], "engine": "f5-lora"},
    ).status_code == 400

    with patch.object(audio.httpx, "AsyncClient", _MockAsyncClient):
        # CosyVoice LoRA
        r_cosy = client.post(
            "/v1/audio/train",
            json={
                "voice_ids": ["lora-ok-v"],
                "engine": "cosyvoice-lora",
                "epochs": 12,
                "learning_rate": 2e-4,
            },
        )
        assert r_cosy.status_code == 202
        jid1 = r_cosy.json()["job_id"]
        assert main.active_alias == "audio:cosyvoice"
        assert main._inflight == 1
        assert posted[-1][1]["samples"] == [
            {"wav_path": "/voices/lora-ok-v/ref.wav", "ref_text": "texto de prueba"}
        ]
        assert posted[-1][1]["output_dir"] == "/voices/lora-ok-v/cosyvoice"
        assert posted[-1][1]["learning_rate"] == 2e-4

        job_states[jid1]["status"] = "completed"
        job_states[jid1]["stage"] = "completed"
        job_states[jid1]["adapter_path"] = "/voices/lora-ok-v/cosyvoice/adapter.pt"
        g_cosy = client.get(f"/v1/audio/train/{jid1}")
        assert g_cosy.status_code == 200
        assert g_cosy.json()["adapter_path"] == str(v_ok / "cosyvoice" / "adapter.pt")
        assert main._inflight == 0

        # F5-TTS LoRA + cancel
        r_f5 = client.post(
            "/v1/audio/train",
            json={"voice_ids": ["lora-ok-v"], "engine": "f5-lora", "epochs": 8},
        )
        assert r_f5.status_code == 202
        jid2 = r_f5.json()["job_id"]
        assert main.active_alias == "audio:f5-tts"
        assert main._inflight == 1
        assert posted[-1][1]["output_dir"] == "/voices/lora-ok-v/f5-tts"

        d_f5 = client.delete(f"/v1/audio/train/{jid2}")
        assert d_f5.status_code == 200
        assert d_f5.json()["status"] == "cancelled"
        assert main._inflight == 0

    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert any(audio.COSYVOICE_IMAGE in c for c in gpu_runs)
    assert any(audio.F5_TTS_IMAGE in c for c in gpu_runs)


def test_speech_forwards_adapter_path_for_cosyvoice_and_f5(monkeypatch, tmp_path):
    client, seen, fake_post = _new_engine_setup(
        monkeypatch, tmp_path, install_dirs=("cosyvoice",)
    )
    f5_dir = tmp_path / "models" / "f5-spanish"
    f5_dir.mkdir(parents=True, exist_ok=True)
    f5_entry = audio._f5_catalog_by_dir("f5-spanish")
    (f5_dir / f5_entry["ckpt"]).write_bytes(b"ckpt")
    (f5_dir / f5_entry["vocab"]).write_text("a\n", encoding="utf-8")

    voices_root = tmp_path / "voices"
    vdir = voices_root / "ne-v"

    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        # Without adapter -> adapter_path omitted
        r_no = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "ne-v", "input": "hola"},
        )
        assert r_no.status_code == 200
        assert "adapter_path" not in seen[-1][1]

        # Create cosyvoice and f5-tts adapters
        (vdir / "cosyvoice").mkdir(parents=True, exist_ok=True)
        (vdir / "cosyvoice" / "adapter.pt").write_bytes(b"cosy-pt")
        (vdir / "f5-tts").mkdir(parents=True, exist_ok=True)
        (vdir / "f5-tts" / "adapter.pt").write_bytes(b"f5-pt")

        r_cosy = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "ne-v", "input": "hola"},
        )
        assert r_cosy.status_code == 200
        assert seen[-1][1]["adapter_path"] == "/voices/ne-v/cosyvoice/adapter.pt"

        r_f5 = client.post(
            "/v1/audio/speech",
            json={"model": "f5-tts", "language": "es", "voice": "ne-v", "input": "hola"},
        )
        assert r_f5.status_code == 200
        assert seen[-1][1]["adapter_path"] == "/voices/ne-v/f5-tts/adapter.pt"


def test_voice_qwen_sft_ready_flag(monkeypatch, tmp_path):
    client = TestClient(main.app, raise_server_exceptions=False)
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    r = client.post(
        "/v1/audio/voices",
        json={"voice_id": "qwen-flag-v1", "wav_b64": wav_b64, "ref_text": "hola"},
    )
    assert r.status_code == 201
    assert r.json()["qwen_sft_ready"] is False

    qwen_dir = tmp_path / "voices" / "qwen-flag-v1" / "qwen-tts"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "model.gguf").write_bytes(b"GGUF")

    listed = client.get("/v1/audio/voices").json()["voices"]
    assert listed[0]["qwen_sft_ready"] is True


def test_qwen_sft_train_validation_routing_and_cancel(monkeypatch, tmp_path):
    v_no_text = tmp_path / "voices" / "qwen-no-text"
    v_no_text.mkdir(parents=True)
    (v_no_text / "ref.wav").write_bytes(_make_wav_bytes())
    (v_no_text / "meta.json").write_text(
        json.dumps({"voice_id": "qwen-no-text", "ref_text": ""}),
        encoding="utf-8",
    )

    v_ok = tmp_path / "voices" / "qwen-ok"
    v_ok.mkdir(parents=True)
    (v_ok / "ref.wav").write_bytes(_make_wav_bytes())
    (v_ok / "meta.json").write_text(
        json.dumps({"voice_id": "qwen-ok", "ref_text": "hola qwen sft"}),
        encoding="utf-8",
    )

    podman_calls: list[tuple[str, ...]] = []

    async def fake_podman(*args, timeout=None):
        podman_calls.append(args)
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    posted: list[tuple[str, dict]] = []
    job_counter = {"n": 0}
    job_states: dict[str, dict] = {}

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, **kwargs):
            job_counter["n"] += 1
            jid = f"qwen-sft-job-{job_counter['n']}"
            payload = kwargs["json"]
            posted.append((url, payload))
            job_states[jid] = {
                "job_id": jid,
                "voice_id": payload["voice_id"],
                "status": "running",
                "stage": "training",
                "epoch": 1,
                "total_epochs": payload["epochs"],
                "loss": 0.04,
                "eta_seconds": 2.0,
                "progress_pct": 50.0,
                "adapter_path": None,
                "gguf_path": None,
                "error": None,
            }
            return httpx.Response(202, json=job_states[jid], request=httpx.Request("POST", url))

        async def get(self, url, **kwargs):
            if url.endswith("/health"):
                return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", url))
            jid = url.rsplit("/", 1)[-1]
            return httpx.Response(200, json=job_states[jid], request=httpx.Request("GET", url))

        async def delete(self, url, **kwargs):
            jid = url.rsplit("/", 1)[-1]
            job_states[jid]["status"] = "cancelled"
            job_states[jid]["stage"] = "cancelled"
            return httpx.Response(200, json=job_states[jid], request=httpx.Request("DELETE", url))

    client = TestClient(main.app, raise_server_exceptions=False)

    assert (
        client.post(
            "/v1/audio/train",
            json={"voice_ids": ["qwen-no-text"], "engine": "qwen-sft"},
        ).status_code
        == 400
    )

    with patch.object(audio.httpx, "AsyncClient", _MockAsyncClient):
        r_start = client.post(
            "/v1/audio/train",
            json={
                "voice_ids": ["qwen-ok"],
                "engine": "qwen-sft",
                "epochs": 6,
                "learning_rate": 1e-4,
            },
        )
        assert r_start.status_code == 202
        jid1 = r_start.json()["job_id"]
        assert main.active_alias == "audio:qwen-tts"
        assert main._inflight == 1
        assert posted[-1][1]["samples"] == [
            {"wav_path": "/voices/qwen-ok/ref.wav", "ref_text": "hola qwen sft"}
        ]
        assert posted[-1][1]["output_dir"] == "/voices/qwen-ok/qwen-tts"

        job_states[jid1]["status"] = "completed"
        job_states[jid1]["stage"] = "completed"
        job_states[jid1]["adapter_path"] = "/voices/qwen-ok/qwen-tts/adapter.pt"
        job_states[jid1]["gguf_path"] = "/voices/qwen-ok/qwen-tts/model.gguf"

        g_res = client.get(f"/v1/audio/train/{jid1}")
        assert g_res.status_code == 200
        assert g_res.json()["adapter_path"] == str(v_ok / "qwen-tts" / "adapter.pt")
        assert g_res.json()["gguf_path"] == str(v_ok / "qwen-tts" / "model.gguf")
        assert main._inflight == 0

        r_cancel_start = client.post(
            "/v1/audio/train",
            json={"voice_ids": ["qwen-ok"], "engine": "qwen-sft", "epochs": 10},
        )
        assert r_cancel_start.status_code == 202
        jid2 = r_cancel_start.json()["job_id"]
        assert main._inflight == 1

        d_res = client.delete(f"/v1/audio/train/{jid2}")
        assert d_res.status_code == 200
        assert d_res.json()["status"] == "cancelled"
        assert main._inflight == 0

    gpu_runs = [c for c in podman_calls if c and c[0] == "run" and audio.AUDIO_GPU_CONTAINER in c]
    assert any(audio.QWEN_TTS_GPU_IMAGE in c for c in gpu_runs)
    assert any(f"{tmp_path / 'voices'}:/voices:rw,z" in c for c in gpu_runs)


def test_speech_forwards_adapter_and_gguf_for_qwen_tts(monkeypatch, tmp_path):
    qwen_dir = tmp_path / "models" / "qwen-tts"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    (qwen_dir / audio.QWEN_MODEL_CATALOG["1.7b-base-q4"]["filename"]).write_bytes(b"qwen")
    (qwen_dir / audio.QWEN_TTS_TOKENIZER).write_bytes(b"tok")

    voices_root = tmp_path / "voices"
    vdir = voices_root / "qwen-sft-v"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "ref.wav").write_bytes(_make_wav_bytes())
    (vdir / "meta.json").write_text(
        json.dumps({"voice_id": "qwen-sft-v", "ref_text": "hola"}),
        encoding="utf-8",
    )

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    seen: list[tuple[str, dict]] = []

    async def fake_post(url, kwargs):
        seen.append((url, kwargs.get("json") or {}))
        if url.endswith("/v1/audio/voices"):
            return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            content=_make_wav_bytes(),
            headers={"content-type": "audio/wav"},
            request=httpx.Request("POST", url),
        )

    client = TestClient(main.app, raise_server_exceptions=False)
    with patch.object(audio.httpx, "AsyncClient", _mock_async_client(fake_post)):
        r_no = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "qwen-sft-v", "input": "hola"},
        )
        assert r_no.status_code == 200
        speech_calls = [s for s in seen if s[0].endswith("/v1/audio/speech")]
        assert "adapter_path" not in speech_calls[-1][1]
        assert "gguf_path" not in speech_calls[-1][1]

        (vdir / "qwen-tts").mkdir(parents=True, exist_ok=True)
        (vdir / "qwen-tts" / "adapter.pt").write_bytes(b"pt")
        (vdir / "qwen-tts" / "model.gguf").write_bytes(b"GGUF")

        r_yes = client.post(
            "/v1/audio/speech",
            json={"model": "qwen-tts", "voice": "qwen-sft-v", "input": "hola"},
        )
        assert r_yes.status_code == 200
        speech_calls = [s for s in seen if s[0].endswith("/v1/audio/speech")]
        assert speech_calls[-1][1]["adapter_path"] == "/voices/qwen-sft-v/qwen-tts/adapter.pt"
        assert speech_calls[-1][1]["gguf_path"] == "/voices/qwen-sft-v/qwen-tts/model.gguf"


def test_train_watcher_releases_gpu_on_completion_and_http_error(monkeypatch, tmp_path):
    import time

    voice_dir = tmp_path / "voices" / "watch-v1"
    voice_dir.mkdir(parents=True)
    (voice_dir / "ref.wav").write_bytes(_make_wav_bytes())

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)
    monkeypatch.setattr(audio, "TRAIN_WATCH_POLL_S", 0.01)

    poll_count = {"n": 0}
    mode = {"kind": "complete"}

    async def fake_post(url, kwargs):
        return httpx.Response(
            202,
            json={"job_id": f"watch-{mode['kind']}", "voice_id": "watch-v1", "status": "queued"},
            request=httpx.Request("POST", url),
        )

    async def fake_get(url, kwargs):
        poll_count["n"] += 1
        if mode["kind"] == "crash":
            raise httpx.ConnectError("container died", request=httpx.Request("GET", url))
        status = "completed" if poll_count["n"] >= 2 else "running"
        return httpx.Response(
            200,
            json={"job_id": "watch-complete", "voice_id": "watch-v1", "status": status},
            request=httpx.Request("GET", url),
        )

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, **kwargs):
            return await fake_post(url, kwargs)

        async def get(self, url, **kwargs):
            return await fake_get(url, kwargs)

    with patch.object(audio.httpx, "AsyncClient", _MockAsyncClient):
        with TestClient(main.app, raise_server_exceptions=False) as client:
            r1 = client.post("/v1/audio/train", json={"voice_id": "watch-v1", "engine": "rvc-v2"})
            assert r1.status_code == 202
            # Wait for background watcher inside the TestClient portal to observe completion
            for _ in range(50):
                if main._inflight == 0:
                    break
                time.sleep(0.02)
            assert main._inflight == 0

            # Subsequent GET on already-released job must not underflow/double-release
            g = client.get("/v1/audio/train/watch-complete")
            assert g.status_code == 200
            assert main._inflight == 0

            # Container crash (HTTPError) during watcher polling also releases GPU
            mode["kind"] = "crash"
            r2 = client.post("/v1/audio/train", json={"voice_id": "watch-v1", "engine": "rvc-v2"})
            assert r2.status_code == 202
            for _ in range(50):
                if main._inflight == 0:
                    break
                time.sleep(0.02)
            assert main._inflight == 0


def test_train_rvc_collects_all_voice_ids_and_blocks_gpu_speech(monkeypatch, tmp_path):
    for vid in ("multi-a", "multi-b"):
        vdir = tmp_path / "voices" / vid
        vdir.mkdir(parents=True)
        (vdir / "ref.wav").write_bytes(_make_wav_bytes())
        (vdir / "meta.json").write_text(json.dumps({"ref_text": "hola"}), encoding="utf-8")

    cosy_dir = tmp_path / "models" / "cosyvoice"
    cosy_dir.mkdir(parents=True, exist_ok=True)
    (cosy_dir / "model.safetensors").write_bytes(b"weights")

    async def fake_podman(*args, timeout=None):
        if args[:2] == ("container", "exists"):
            return 1, "", ""
        if args[:2] == ("inspect", "--format"):
            return 0, "true\n", ""
        return 0, "", ""

    monkeypatch.setattr(main, "_podman_exec", fake_podman)

    posted_payloads: list[dict] = []

    async def fake_post(url, kwargs):
        posted_payloads.append(kwargs.get("json") or {})
        if url.endswith("/train"):
            return httpx.Response(
                202,
                json={"job_id": "job-multi", "voice_id": "multi-a", "status": "queued"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            content=_make_wav_bytes(),
            headers={"content-type": "audio/wav"},
            request=httpx.Request("POST", url),
        )

    async def fake_get(url, kwargs):
        return httpx.Response(
            200,
            json={"job_id": "job-multi", "voice_id": "multi-a", "status": "running"},
            request=httpx.Request("GET", url),
        )

    async def fake_delete(url, kwargs):
        return httpx.Response(
            200,
            json={"job_id": "job-multi", "voice_id": "multi-a", "status": "cancelled"},
            request=httpx.Request("DELETE", url),
        )

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, **kwargs):
            return await fake_post(url, kwargs)

        async def get(self, url, **kwargs):
            return await fake_get(url, kwargs)

        async def delete(self, url, **kwargs):
            return await fake_delete(url, kwargs)

    client = TestClient(main.app, raise_server_exceptions=False)
    with patch.object(audio.httpx, "AsyncClient", _MockAsyncClient):
        r = client.post(
            "/v1/audio/train",
            json={"voice_ids": ["multi-a", "multi-b"], "engine": "rvc-v2"},
        )
        assert r.status_code == 202
        assert posted_payloads[0]["input_wavs"] == [
            "/voices/multi-a/ref.wav",
            "/voices/multi-b/ref.wav",
        ]

        # Concurrent GPU /v1/audio/speech must be rejected while training is active
        sp = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "multi-a", "input": "hola", "device": "gpu"},
        )
        assert sp.status_code == 409

        d = client.delete("/v1/audio/train/job-multi")
        assert d.status_code == 200
        assert main._inflight == 0

        # Once training is cancelled/released, GPU speech proceeds normally
        sp2 = client.post(
            "/v1/audio/speech",
            json={"model": "cosyvoice", "voice": "multi-a", "input": "hola", "device": "gpu"},
        )
        assert sp2.status_code == 200


def test_live_ws_auth_and_disabled_close_cleanly_with_1008(monkeypatch):
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(main.app, raise_server_exceptions=False)

    # Unauthorized WS connection receives JSON error frame and closes with 1008
    monkeypatch.setattr(main, "_load_keys", lambda: {"secret-key"})
    with client.websocket_connect("/v1/audio/live") as ws:
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "api key" in err["detail"].lower()
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
        assert exc_info.value.code == 1008

    # Disabled audio subsystem receives JSON error frame and closes with 1008
    monkeypatch.setattr(main, "_load_keys", lambda: set())
    monkeypatch.setenv("AUDIO_ENABLED", "off")
    with client.websocket_connect("/v1/audio/live") as ws:
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "disabled" in err["detail"].lower()
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
        assert exc_info.value.code == 1008




