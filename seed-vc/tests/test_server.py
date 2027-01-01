"""Unit tests for the Seed-VC FastAPI + WebSocket server."""

import base64
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    """Deterministic in-memory stand-in for SeedVCEngine."""

    init_calls: list[tuple[str, str]] = []
    convert_full_calls: list[dict] = []
    prepare_calls: list[dict] = []
    convert_chunk_calls: list[dict] = []

    def __init__(self, model_dir: str, device: str = "cpu") -> None:
        FakeEngine.init_calls.append((model_dir, device))

    def prepare_reference(self, ref_16k: np.ndarray, f0_condition: bool = True) -> dict:
        FakeEngine.prepare_calls.append({"len": len(ref_16k), "f0_condition": f0_condition})
        return {"f0_condition": f0_condition, "ref_len": len(ref_16k)}

    def convert_chunk(
        self,
        source_16k: np.ndarray,
        ref_state: dict,
        f0_condition: bool = True,
        pitch_shift: float = 0.0,
        diffusion_steps: int = 10,
        inference_cfg_rate: float = 0.7,
        auto_f0_adjust: bool = True,
        target_sr: int = 16000,
    ) -> np.ndarray:
        FakeEngine.convert_chunk_calls.append(
            {
                "len": len(source_16k),
                "f0_condition": f0_condition,
                "pitch_shift": pitch_shift,
                "diffusion_steps": diffusion_steps,
                "inference_cfg_rate": inference_cfg_rate,
                "auto_f0_adjust": auto_f0_adjust,
                "target_sr": target_sr,
            }
        )
        t = np.arange(len(source_16k), dtype=np.float32) / float(target_sr)
        return 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    def convert_full(
        self,
        source_bytes: bytes,
        ref_bytes: bytes,
        f0_condition: bool = True,
        pitch_shift: float = 0.0,
        diffusion_steps: int = 10,
        inference_cfg_rate: float = 0.7,
        auto_f0_adjust: bool = True,
    ) -> tuple[np.ndarray, int]:
        FakeEngine.convert_full_calls.append(
            {
                "source_len": len(source_bytes),
                "ref_len": len(ref_bytes),
                "f0_condition": f0_condition,
                "pitch_shift": pitch_shift,
                "diffusion_steps": diffusion_steps,
                "inference_cfg_rate": inference_cfg_rate,
                "auto_f0_adjust": auto_f0_adjust,
            }
        )
        sr = 44100 if f0_condition else 22050
        return np.zeros(sr // 2, dtype=np.float32), sr


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("SEEDVC_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("SEEDVC_DEVICE", "cpu")
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeEngine.init_calls = []
    FakeEngine.convert_full_calls = []
    FakeEngine.prepare_calls = []
    FakeEngine.convert_chunk_calls = []
    mod = importlib.import_module("server")
    monkeypatch.setattr(mod, "SeedVCEngine", FakeEngine)
    yield mod
    sys.modules.pop("server", None)


def _wav_bytes(duration_s: float = 0.25, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sf.write(buf, 0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr, format="WAV")
    return buf.getvalue()


def _wav_b64(duration_s: float = 0.25, sr: int = 16000) -> str:
    return base64.b64encode(_wav_bytes(duration_s, sr)).decode()


def test_health_before_and_after_load(server, tmp_path):
    client = TestClient(server.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False, "device": "cpu"}

    r_conv = client.post(
        "/convert",
        json={"source_wav_b64": _wav_b64(), "ref_wav_b64": _wav_b64()},
    )
    assert r_conv.status_code == 200
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "device": "cpu"}
    assert FakeEngine.init_calls == [(str(tmp_path), "cpu")]


def test_convert_json_returns_wav_and_headers(server):
    client = TestClient(server.app)
    r = client.post(
        "/convert",
        json={
            "source_wav": _wav_b64(),
            "ref_wav": _wav_b64(),
            "f0_condition": True,
            "pitch_shift": 2.0,
            "diffusion_steps": 8,
            "inference_cfg_rate": 0.6,
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["X-Audio-Duration-S"] == "0.500"
    for h in ("X-Gen-Time-S", "X-RTF"):
        assert h in r.headers

    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 44100
    assert len(data) == 22050
    call = FakeEngine.convert_full_calls[0]
    assert call["f0_condition"] is True
    assert call["pitch_shift"] == 2.0
    assert call["diffusion_steps"] == 8
    assert call["inference_cfg_rate"] == 0.6


def test_convert_multipart_returns_wav(server):
    client = TestClient(server.app)
    r = client.post(
        "/convert",
        files={
            "source_wav": ("src.wav", _wav_bytes(), "audio/wav"),
            "ref_wav": ("ref.wav", _wav_bytes(), "audio/wav"),
        },
        data={"f0_condition": "false", "pitch_shift": "-1", "diffusion_steps": "6"},
    )
    assert r.status_code == 200, r.text
    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 22050
    assert len(data) == 11025
    assert FakeEngine.convert_full_calls[0]["f0_condition"] is False
    assert FakeEngine.convert_full_calls[0]["pitch_shift"] == -1.0
    assert FakeEngine.convert_full_calls[0]["diffusion_steps"] == 6


def test_convert_validation_and_missing_model_dir(server, monkeypatch):
    client = TestClient(server.app)
    assert client.post("/convert", json={"source_wav_b64": "!!!"}).status_code == 400
    assert client.post("/convert", json={"source_wav_b64": "not_b64!", "ref_wav_b64": _wav_b64()}).status_code == 400

    monkeypatch.setattr(server, "MODEL_DIR", "/nonexistent/seedvc/dir")
    monkeypatch.setattr(server, "_engine", None)
    r = client.post("/convert", json={"source_wav_b64": _wav_b64(), "ref_wav_b64": _wav_b64()})
    assert r.status_code == 503


def test_ws_live_streams_pcm16_and_metrics(server, tmp_path):
    ref_file = tmp_path / "ref.wav"
    ref_file.write_bytes(_wav_bytes(0.5, 16000))

    client = TestClient(server.app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(
            json.dumps(
                {
                    "ref_path": str(ref_file),
                    "f0_condition": True,
                    "pitch_shift": 1.0,
                    "diffusion_steps": 10,
                    "inference_cfg_rate": 0.7,
                    "sample_rate": 16000,
                    "chunk_ms": 250,
                    "overlap_ms": 100,
                }
            )
        )
        # Send 500 ms (8000 samples) -> should emit 2 chunks of 250 ms (4000 samples = 8000 bytes each)
        pcm_in = server.float32_to_pcm16(np.zeros(8000, dtype=np.float32))
        ws.send_bytes(pcm_in)

        for _ in range(2):
            out_bytes = ws.receive_bytes()
            assert len(out_bytes) == 4000 * 2
            metrics = json.loads(ws.receive_text())
            assert metrics["type"] == "metrics"
            assert metrics["samples"] == 4000
            assert metrics["latency_ms"] >= 0.0

        ws.send_text(json.dumps({"type": "ping"}))
        assert json.loads(ws.receive_text()) == {"type": "pong"}

        # Partial 100 ms chunk then flush
        ws.send_bytes(server.float32_to_pcm16(np.zeros(1600, dtype=np.float32)))
        ws.send_text(json.dumps({"type": "flush"}))
        flushed_bytes = ws.receive_bytes()
        assert len(flushed_bytes) == 1600 * 2
        assert json.loads(ws.receive_text())["type"] == "metrics"
        assert json.loads(ws.receive_text()) == {"type": "flushed"}

    assert FakeEngine.prepare_calls[0]["f0_condition"] is True
    assert len(FakeEngine.convert_chunk_calls) == 3


def test_ws_live_rejects_bad_handshake(server):
    client = TestClient(server.app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"f0_condition": True}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"


def test_sola_crossfade_and_streaming_buffer(server):
    # Phase-shifted sine wave: SOLA should align offset > 0 and produce finite blended samples
    sr = 16000
    t = np.arange(2000, dtype=np.float32) / float(sr)
    wave = np.sin(2.0 * np.pi * 200.0 * t)
    prev_tail = wave[:800]
    curr_head = np.concatenate([np.zeros(25, dtype=np.float32), wave[:1000]])
    blended, offset = server.sola_crossfade(prev_tail, curr_head, search_samples=64)
    assert len(blended) == 800
    assert offset == 25
    assert np.all(np.isfinite(blended))

    buf = server.StreamingAudioBuffer(sample_rate=16000, chunk_ms=250, overlap_ms=100, context_ms=500)
    assert buf.chunk_samples == 4000
    assert buf.overlap_samples == 1600
    assert buf.push_pcm16(server.float32_to_pcm16(np.ones(2000, dtype=np.float32))) == []
    windows = buf.push_pcm16(server.float32_to_pcm16(np.ones(2000, dtype=np.float32)))
    assert len(windows) == 1
    win, valid = windows[0]
    assert valid == 4000 and len(win) == 4000

    out1 = buf.apply_output_overlap(np.ones(6000, dtype=np.float32), 4000)
    out2 = buf.apply_output_overlap(np.ones(6000, dtype=np.float32), 4000)
    assert len(out1) == 4000 and len(out2) == 4000
    assert np.allclose(out2, 1.0, atol=1e-4)


def test_ws_live_midstream_config_updates_params(server, tmp_path):
    ref_file = tmp_path / "ref.wav"
    ref_file.write_bytes(_wav_bytes(0.5, 16000))

    client = TestClient(server.app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(
            json.dumps(
                {
                    "ref_path": str(ref_file),
                    "pitch_shift": 1.0,
                    "diffusion_steps": 10,
                    "inference_cfg_rate": 0.7,
                    "sample_rate": 16000,
                    "chunk_ms": 250,
                    "overlap_ms": 100,
                    "emit_metrics": False,
                }
            )
        )
        pcm_in = server.float32_to_pcm16(np.zeros(4000, dtype=np.float32))
        ws.send_bytes(pcm_in)
        assert len(ws.receive_bytes()) == 4000 * 2

        ws.send_text(
            json.dumps(
                {
                    "type": "config",
                    "pitch_shift": 5.0,
                    "diffusion_steps": 20,
                    "inference_cfg_rate": 0.9,
                }
            )
        )
        ws.send_bytes(pcm_in)
        assert len(ws.receive_bytes()) == 4000 * 2

        # Invalid config value returns an error frame without dropping the stream
        ws.send_text(json.dumps({"type": "config", "pitch_shift": "not-a-number"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"

    assert len(FakeEngine.convert_chunk_calls) == 2
    assert FakeEngine.convert_chunk_calls[0]["pitch_shift"] == 1.0
    assert FakeEngine.convert_chunk_calls[0]["diffusion_steps"] == 10
    assert FakeEngine.convert_chunk_calls[0]["inference_cfg_rate"] == 0.7
    assert FakeEngine.convert_chunk_calls[1]["pitch_shift"] == 5.0
    assert FakeEngine.convert_chunk_calls[1]["diffusion_steps"] == 20
    assert FakeEngine.convert_chunk_calls[1]["inference_cfg_rate"] == 0.9
