import base64
import io
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

HERE = os.path.dirname(os.path.abspath(__file__))
ZONOS_DIR = os.path.dirname(HERE)


def _wav_bytes(duration=0.2, sr=24000):
    data = np.zeros((int(duration * sr), 1), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


class _FakeInputs(dict):
    def to(self, dev):
        return self


@pytest.fixture
def server_mod(tmp_path, monkeypatch):
    """Import zonos3/server.py with stubbed torch/transformers/safetensors."""
    state = {"chat": [], "gen": [], "load_file": [], "saved_audio": None, "fail_gen": False}

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    torch_stub.manual_seed = lambda s: state.setdefault("seeds", []).append(s)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    st_pkg = types.ModuleType("safetensors")
    st_torch = types.ModuleType("safetensors.torch")

    def _load(path):
        state["load_file"].append(path)
        return {"codes": [11, 22, 33]}

    st_torch.load_file = _load
    monkeypatch.setitem(sys.modules, "safetensors", st_pkg)
    monkeypatch.setitem(sys.modules, "safetensors.torch", st_torch)

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def apply_chat_template(self, conversation, tokenize=True, return_dict=True, processor_kwargs=None):
            state["chat"].append((conversation, processor_kwargs))
            return _FakeInputs(audio=[1])

        def decode(self, audio_sequences, sequences):
            return (44100, np.zeros(4410, dtype=np.float32))

        def save_audio(self, audio, path):
            sr, arr = audio
            state["saved_audio"] = (sr, len(arr))
            sf.write(path, arr, sr, format="WAV")

    class _FakeModel:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def to(self, dev):
            return self

        def generate(self, **kwargs):
            if state["fail_gen"]:
                raise RuntimeError(f"boom at {MODEL_DIR}")
            state["gen"].append(kwargs)
            return types.SimpleNamespace(audio_sequences=np.zeros((1, 5)), sequences=np.zeros((1, 3)))

    tf_stub = types.ModuleType("transformers")
    tf_stub.AutoProcessor = _FakeProcessor
    tf_stub.Zonos3MiniForConditionalGeneration = _FakeModel
    monkeypatch.setitem(sys.modules, "transformers", tf_stub)

    MODEL_DIR = str(tmp_path / "zonos3")
    os.makedirs(MODEL_DIR, exist_ok=True)
    monkeypatch.setenv("ZONOS3_MODEL_DIR", MODEL_DIR)
    monkeypatch.syspath_prepend(ZONOS_DIR)
    monkeypatch.delitem(sys.modules, "server", raising=False)
    import server  # noqa: E402

    monkeypatch.setattr(server, "MODEL_DIR", MODEL_DIR)
    server._processor = None
    server._model = None
    server._loaded_model_name = None
    return server, state, MODEL_DIR


def test_health_reports_model_state(server_mod):
    server, _state, _dir = server_mod
    client = TestClient(server.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "loaded_model": None}


def test_voice_clone_returns_wav_with_timing_headers(server_mod):
    server, state, _dir = server_mod
    client = TestClient(server.app)
    ref = base64.b64encode(_wav_bytes()).decode()
    r = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": ref, "language": "es"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert abs(float(r.headers["x-audio-duration-s"]) - 0.100) < 0.01
    assert float(r.headers["x-gen-time-s"]) >= 0.0
    assert "x-rtf" in r.headers
    data, sr = sf.read(io.BytesIO(r.content), always_2d=True)
    assert sr == 44100 and data.shape[0] == 4410
    conv, pkwargs = state["chat"][0]
    content = conv[0]["content"]
    assert content[0]["type"] == "audio" and content[0]["url"].endswith(".wav")
    assert content[1] == {"type": "text", "text": "Hola"}
    assert pkwargs == {"language": "es"}
    assert state["load_file"] == []


def test_preset_voice_passes_speaker_codes(server_mod):
    server, state, model_dir = server_mod
    os.makedirs(os.path.join(model_dir, "voices"), exist_ok=True)
    with open(os.path.join(model_dir, "voices", "Savannah.safetensors"), "wb") as fh:
        fh.write(b"stub")
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "Savannah", "language": "en", "seed": 7})
    assert r.status_code == 200
    conv, pkwargs = state["chat"][0]
    assert conv[0]["content"][0] == {"type": "audio"}
    assert pkwargs == {"language": "en", "speaker_audio_codes": [[11, 22, 33]]}
    assert state["load_file"][0].endswith(os.path.join("voices", "Savannah.safetensors"))
    assert 7 in state["seeds"]


def test_requires_reference_or_voice(server_mod):
    server, _state, _dir = server_mod
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hola"})
    assert r.status_code == 400
    assert "ref_wav_b64 or voice" in r.json()["detail"]


def test_invalid_base64_and_language_and_empty_input(server_mod):
    server, _state, _dir = server_mod
    client = TestClient(server.app)
    bad = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": "!!!not-b64!!!"})
    assert bad.status_code == 400
    lang = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": "AAAA", "language": "xx"})
    assert lang.status_code == 400
    empty = client.post("/v1/audio/speech", json={"input": ""})
    assert empty.status_code == 422


def test_unknown_preset_voice_returns_404(server_mod):
    server, _state, _dir = server_mod
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "Nobody"})
    assert r.status_code == 404


def test_missing_model_dir_returns_503(server_mod, monkeypatch):
    server, _state, _dir = server_mod
    monkeypatch.setattr(server, "MODEL_DIR", "/nonexistent/zonos3")
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": base64.b64encode(_wav_bytes()).decode()})
    assert r.status_code == 503
    assert r.json()["detail"] == "ZONOS3 model is not installed"
    assert "/nonexistent" not in r.text


def test_generation_error_returns_500_without_path_leak(server_mod):
    server, state, model_dir = server_mod
    state["fail_gen"] = True
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": base64.b64encode(_wav_bytes()).decode()})
    assert r.status_code == 500
    assert r.json()["detail"] == "Speech generation failed"
    assert model_dir not in r.text


def test_temporary_files_are_cleaned_up(server_mod, tmp_path):
    server, state, _dir = server_mod
    client = TestClient(server.app)
    before = set(os.listdir("/tmp"))
    r = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": base64.b64encode(_wav_bytes()).decode()})
    assert r.status_code == 200
    leaked = [name for name in set(os.listdir("/tmp")) - before if name.endswith(".wav") and "tmp" in name]
    assert not leaked
