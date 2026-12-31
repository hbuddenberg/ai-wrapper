import base64
import importlib
import io
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeRef:
    def __init__(self, audio, text):
        self.audio = audio
        self.text = text


class FakeReq:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeResult:
    def __init__(self, code, audio=None, error=None):
        self.code = code
        self.audio = audio
        self.error = error


class FakeEngine:
    calls: list = []
    init_args: list = []
    results = None  # override per test

    def __init__(self, llama_queue, decoder_model, precision, compile=False):
        FakeEngine.init_args.append(
            {"llama_queue": llama_queue, "decoder_model": decoder_model, "precision": precision}
        )

    def inference(self, req):
        FakeEngine.calls.append(req)
        if FakeEngine.results is not None:
            yield from FakeEngine.results
            return
        seg = np.zeros(22050, dtype=np.float32)
        yield FakeResult("header")
        yield FakeResult("segment", audio=(44100, seg))
        yield FakeResult("final", audio=(44100, np.zeros(44100, dtype=np.float32)))  # 1.0 s


def _install_stubs(monkeypatch, with_fish=True):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    fake_torch.float16 = "float16"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    names = [
        "fish_speech",
        "fish_speech.inference_engine",
        "fish_speech.models",
        "fish_speech.models.text2semantic",
        "fish_speech.models.text2semantic.inference",
        "fish_speech.models.dac",
        "fish_speech.models.dac.inference",
        "fish_speech.utils",
        "fish_speech.utils.schema",
    ]
    if not with_fish:
        for n in names:
            monkeypatch.setitem(sys.modules, n, None)  # forces ImportError
        return
    mods = {n: types.ModuleType(n) for n in names}
    mods["fish_speech.inference_engine"].TTSInferenceEngine = FakeEngine
    mods["fish_speech.models.text2semantic.inference"].launch_thread_safe_queue = (
        lambda **kw: ("llama_queue", kw)
    )
    mods["fish_speech.models.dac.inference"].load_model = lambda **kw: ("decoder", kw)
    mods["fish_speech.utils.schema"].ServeTTSRequest = FakeReq
    mods["fish_speech.utils.schema"].ServeReferenceAudio = FakeRef
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)


def _load_server(monkeypatch, tmp_path, with_fish=True):
    _install_stubs(monkeypatch, with_fish)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "codec.pth").write_bytes(b"x")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("FISH_MODEL_DIR", str(model_dir))
    monkeypatch.delenv("FISH_DEVICE", raising=False)
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeEngine.calls = []
    FakeEngine.init_args = []
    FakeEngine.results = None
    return importlib.import_module("server")


@pytest.fixture
def server(monkeypatch, tmp_path):
    mod = _load_server(monkeypatch, tmp_path)
    yield mod
    sys.modules.pop("server", None)


@pytest.fixture
def server_no_fish(monkeypatch, tmp_path):
    mod = _load_server(monkeypatch, tmp_path, with_fish=False)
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
    ref = _ref_b64()
    r = client.post("/v1/audio/speech", json={
        "input": "Hola mundo", "ref_wav_b64": ref, "ref_text": "texto de referencia",
        "language": "es", "instruct": "calm", "speed": 1.2,
    })
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    for h in ("X-Audio-Duration-S", "X-Gen-Time-S", "X-RTF"):
        assert h in r.headers
    assert r.headers["X-Audio-Duration-S"] == "1.000"
    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 44100 and data.ndim == 1 and len(data) == 44100

    init = FakeEngine.init_args[0]
    assert init["precision"] == "float16"
    assert init["llama_queue"][1]["checkpoint_path"] == str(tmp_path / "model")
    assert init["llama_queue"][1]["device"] == "cpu"
    assert init["decoder_model"][1]["checkpoint_path"] == str(tmp_path / "model" / "codec.pth")

    req = FakeEngine.calls[0]
    assert req.text == "Hola mundo"
    assert req.reference_id is None and req.format == "wav" and req.streaming is False
    assert req.max_new_tokens == 1024 and req.chunk_length == 200
    assert req.top_p == 0.8 and req.repetition_penalty == 1.1 and req.temperature == 0.8
    assert len(req.references) == 1
    assert req.references[0].text == "texto de referencia"
    assert req.references[0].audio == base64.b64decode(ref)
    assert client.get("/health").json() == {"status": "ok", "loaded_model": "openaudio-s1-mini"}


def test_segments_concatenated_and_sample_rate_from_result(server):
    FakeEngine.results = [
        FakeResult("segment", audio=(24000, np.zeros(12000, dtype=np.float32))),
        FakeResult("segment", audio=(24000, np.zeros((1, 12000), dtype=np.float32))),
    ]
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 200, r.text
    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and len(data) == 24000
    assert r.headers["X-Audio-Duration-S"] == "1.000"


def test_no_ref_text_sends_no_references(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 200
    assert FakeEngine.calls[0].references == []


def test_invalid_base64_is_400(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": "not base64!!"})
    assert r.status_code == 400
    assert r.json() == {"detail": "Invalid base64 ref_wav_b64"}
    assert FakeEngine.calls == []


def test_empty_decoded_payload_is_400(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": "===="})
    assert r.status_code == 400
    assert FakeEngine.calls == []


def test_empty_input_is_422(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 422
    assert FakeEngine.calls == []


def test_missing_engine_is_503_and_health_ok(server_no_fish):
    assert server_no_fish.FISH_AVAILABLE is False
    client = TestClient(server_no_fish.app)
    assert client.get("/health").status_code == 200
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 503
    assert r.json() == {"detail": "Fish/OpenAudio engine is not available in this image"}


def test_missing_model_dir_is_503_without_path(server, monkeypatch, tmp_path):
    missing = str(tmp_path / "nope")
    monkeypatch.setattr(server, "MODEL_DIR", missing)
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 503
    assert missing not in r.text
    assert FakeEngine.init_args == []


def test_generation_error_does_not_leak_and_cleans_temp(server, monkeypatch, tmp_path):
    def boom(self, req):
        raise RuntimeError(f"secret failure at {tmp_path}/scratch/x.wav")

    monkeypatch.setattr(FakeEngine, "inference", boom)
    client = TestClient(server.app, raise_server_exceptions=False)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64(), "ref_text": "t"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Speech generation failed"}
    assert str(tmp_path) not in r.text
    assert os.listdir(tmp_path / "scratch") == []


def test_error_result_is_500(server):
    FakeEngine.results = [FakeResult("error", error=RuntimeError("/secret/path"))]
    client = TestClient(server.app, raise_server_exceptions=False)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 500
    assert r.json() == {"detail": "Speech generation failed"}


def test_temp_file_cleaned_after_success(server, tmp_path):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 200
    assert os.listdir(tmp_path / "scratch") == []


def test_non_audio_reference_is_400_and_cleaned(server, tmp_path):
    client = TestClient(server.app)
    bad = base64.b64encode(b"definitely not audio").decode()
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": bad})
    assert r.status_code == 400
    assert r.json() == {"detail": "Invalid reference audio"}
    assert FakeEngine.calls == []
    assert os.listdir(tmp_path / "scratch") == []
