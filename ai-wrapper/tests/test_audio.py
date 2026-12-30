"""Unit tests for /v1/audio/* endpoints (mocking podman and httpx)."""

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
    monkeypatch.setattr(audio, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(audio, "AUDIO_ENABLED", True)
    monkeypatch.setattr(audio, "_cpu_tts_started", False)
    monkeypatch.setattr(audio, "_cpu_tts_last_used", None)
    monkeypatch.setattr(audio, "_analyzer_started", False)
    monkeypatch.setattr(audio, "_analyzer_last_used", None)
    monkeypatch.setattr(audio, "_gpu_audio_container_active", False)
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


def test_speech_routing_cpu_vs_gpu_and_headers(monkeypatch):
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
