import base64
import importlib
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeTTS:
    sr = 24000
    calls: list = []
    load_args: list = []

    @classmethod
    def from_local(cls, ckpt_dir, device):
        cls.load_args.append((ckpt_dir, device))
        return cls()

    def generate(self, text, language_id, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5, temperature=0.8):
        FakeTTS.calls.append({
            "text": text,
            "language_id": language_id,
            "audio_prompt_path": audio_prompt_path,
            "prompt_existed": bool(audio_prompt_path and os.path.exists(audio_prompt_path)),
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
        })
        return np.zeros((1, 12000), dtype=np.float32)  # 0.5 s at 24 kHz


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    pkg = types.ModuleType("chatterbox")
    mtl = types.ModuleType("chatterbox.mtl_tts")
    mtl.ChatterboxMultilingualTTS = FakeTTS
    mtl.SUPPORTED_LANGUAGES = {"es": "Spanish", "en": "English"}
    pkg.mtl_tts = mtl
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "chatterbox", pkg)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl)
    monkeypatch.setenv("CHATTERBOX_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("CHATTERBOX_DEVICE", raising=False)
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeTTS.calls = []
    FakeTTS.load_args = []
    mod = importlib.import_module("server")
    yield mod
    sys.modules.pop("server", None)


def _ref_b64() -> str:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def test_health_shape(server):
    client = TestClient(server.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "loaded_model": None}


def test_speech_returns_wav_with_metrics_headers(server, tmp_path):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={
        "input": "Hola mundo", "ref_wav_b64": _ref_b64(), "language": "es-MX",
        "exaggeration": 0.7, "cfg_weight": 0.3, "temperature": 0.6, "speed": 1.2,
    })
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    for h in ("X-Audio-Duration-S", "X-Gen-Time-S", "X-RTF"):
        assert h in r.headers
    assert r.headers["X-Audio-Duration-S"] == "0.500"
    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and data.ndim == 1 and len(data) == 12000

    assert FakeTTS.load_args == [(str(tmp_path), "cpu")]
    call = FakeTTS.calls[0]
    assert call["text"] == "Hola mundo"
    assert call["language_id"] == "es"
    assert call["exaggeration"] == 0.7 and call["cfg_weight"] == 0.3 and call["temperature"] == 0.6
    assert call["prompt_existed"] is True
    assert not os.path.exists(call["audio_prompt_path"])  # temp file cleaned up
    assert client.get("/health").json() == {"status": "ok", "loaded_model": "chatterbox-multilingual"}


def test_invalid_base64_is_400(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": "not base64!!"})
    assert r.status_code == 400
    assert r.json() == {"detail": "Invalid base64 ref_wav_b64"}
    assert FakeTTS.calls == []


def test_empty_input_is_422(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 422
    assert FakeTTS.calls == []


def test_unsupported_language_is_400(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "x", "ref_wav_b64": _ref_b64(), "language": "xx"})
    assert r.status_code == 400
    assert FakeTTS.calls == []


def test_generation_error_does_not_leak_and_cleans_temp(server, monkeypatch):
    seen = {}

    def boom(self, text, language_id, audio_prompt_path=None, **kw):
        seen["path"] = audio_prompt_path
        raise RuntimeError(f"secret failure at {audio_prompt_path}")

    monkeypatch.setattr(FakeTTS, "generate", boom)
    client = TestClient(server.app, raise_server_exceptions=False)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 500
    assert r.json() == {"detail": "Speech generation failed"}
    assert seen["path"] not in r.text
    assert not os.path.exists(seen["path"])


def test_missing_model_dir_is_503_without_path(server, monkeypatch, tmp_path):
    missing = str(tmp_path / "nope")
    monkeypatch.setattr(server, "MODEL_DIR", missing)
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 503
    assert missing not in r.text
