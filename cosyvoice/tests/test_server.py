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


class FakeTensor:
    """Minimal torch.Tensor stand-in: (1, N) float32 with detach/cpu/numpy."""

    def __init__(self, n):
        self._arr = np.zeros((1, n), dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


def _record(method, **kw):
    path = kw.get("prompt_wav")
    kw["prompt_existed"] = bool(path and os.path.exists(path))
    kw["method"] = method
    FakeModel.calls.append(kw)


class FakeModel:
    sample_rate = 24000
    calls: list = []
    load_args: list = []

    def __init__(self, model_dir):
        FakeModel.load_args.append(model_dir)

    def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, stream=False, speed=1.0):
        _record("zero_shot", tts_text=tts_text, prompt_text=prompt_text, prompt_wav=prompt_wav,
                stream=stream, speed=speed)
        # two chunks of 0.25 s -> concatenated 0.5 s
        yield {"tts_speech": FakeTensor(6000)}
        yield {"tts_speech": FakeTensor(6000)}

    def inference_cross_lingual(self, tts_text, prompt_wav, stream=False, speed=1.0):
        _record("cross_lingual", tts_text=tts_text, prompt_wav=prompt_wav, stream=stream, speed=speed)
        yield {"tts_speech": FakeTensor(12000)}

    def inference_instruct2(self, tts_text, instruct_text, prompt_wav, stream=False, speed=1.0):
        _record("instruct2", tts_text=tts_text, instruct_text=instruct_text, prompt_wav=prompt_wav,
                stream=stream, speed=speed)
        yield {"tts_speech": FakeTensor(12000)}


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    pkg = types.ModuleType("cosyvoice")
    cli = types.ModuleType("cosyvoice.cli")
    mod_cv = types.ModuleType("cosyvoice.cli.cosyvoice")
    mod_cv.AutoModel = FakeModel
    pkg.cli = cli
    cli.cosyvoice = mod_cv
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "cosyvoice", pkg)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli", cli)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli.cosyvoice", mod_cv)
    monkeypatch.setenv("COSYVOICE_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("COSYVOICE_DEVICE", raising=False)
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeModel.calls = []
    FakeModel.load_args = []
    mod = importlib.import_module("server")
    yield mod
    sys.modules.pop("server", None)


@pytest.fixture
def server_real_torch(monkeypatch, tmp_path):
    import torch

    class FakeNNModel:
        sample_rate = 24000
        calls: list = []

        def __init__(self, model_dir):
            self.model_dir = model_dir
            self.llm = torch.nn.Linear(8, 8)
            self._active_adapter = None

        def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, stream=False, speed=1.0):
            FakeNNModel.calls.append(
                {
                    "tts_text": tts_text,
                    "prompt_text": prompt_text,
                    "active_adapter": self._active_adapter,
                    "weight_sum": float(self.llm.weight.detach().sum().item()),
                }
            )
            yield {"tts_speech": torch.zeros((1, 4800), dtype=torch.float32)}

    pkg = types.ModuleType("cosyvoice")
    cli = types.ModuleType("cosyvoice.cli")
    mod_cv = types.ModuleType("cosyvoice.cli.cosyvoice")
    mod_cv.AutoModel = FakeNNModel
    pkg.cli = cli
    cli.cosyvoice = mod_cv
    monkeypatch.setitem(sys.modules, "cosyvoice", pkg)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli", cli)
    monkeypatch.setitem(sys.modules, "cosyvoice.cli.cosyvoice", mod_cv)
    monkeypatch.setenv("COSYVOICE_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("COSYVOICE_DEVICE", "cpu")
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    mod = importlib.import_module("server")
    mod._FakeNNModel = FakeNNModel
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


def test_zero_shot_returns_wav_with_metrics_headers(server, tmp_path):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={
        "input": "Hola mundo", "ref_wav_b64": _ref_b64(), "ref_text": "texto de referencia",
        "speed": 1.2,
    })
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    for h in ("X-Audio-Duration-S", "X-Gen-Time-S", "X-RTF"):
        assert h in r.headers
    assert r.headers["X-Audio-Duration-S"] == "0.500"
    data, sr = sf.read(io.BytesIO(r.content))
    assert sr == 24000 and data.ndim == 1 and len(data) == 12000

    assert FakeModel.load_args == [str(tmp_path)]
    assert len(FakeModel.calls) == 1
    call = FakeModel.calls[0]
    assert call["method"] == "zero_shot"
    assert call["tts_text"] == "Hola mundo"
    assert call["prompt_text"] == "You are a helpful assistant.<|endofprompt|>texto de referencia"
    assert call["stream"] is False and call["speed"] == 1.2
    assert call["prompt_existed"] is True
    assert not os.path.exists(call["prompt_wav"])  # temp file cleaned up
    assert client.get("/health").json() == {"status": "ok", "loaded_model": "cosyvoice3"}


def test_empty_ref_text_uses_cross_lingual(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "Hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 200, r.text
    assert [c["method"] for c in FakeModel.calls] == ["cross_lingual"]
    assert FakeModel.calls[0]["stream"] is False
    assert not os.path.exists(FakeModel.calls[0]["prompt_wav"])


def test_instruct_prefers_instruct2(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={
        "input": "Hola", "ref_wav_b64": _ref_b64(), "ref_text": "ref", "instruct": "habla alegre",
    })
    assert r.status_code == 200, r.text
    assert [c["method"] for c in FakeModel.calls] == ["instruct2"]
    assert FakeModel.calls[0]["instruct_text"] == "You are a helpful assistant. habla alegre<|endofprompt|>"


def test_instruct_ignored_when_method_missing(server, monkeypatch):
    monkeypatch.delattr(FakeModel, "inference_instruct2")
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={
        "input": "Hola", "ref_wav_b64": _ref_b64(), "ref_text": "ref", "instruct": "habla alegre",
    })
    assert r.status_code == 200, r.text
    assert [c["method"] for c in FakeModel.calls] == ["zero_shot"]


def test_blank_instruct_is_ignored(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={
        "input": "Hola", "ref_wav_b64": _ref_b64(), "ref_text": "ref", "instruct": "   ",
    })
    assert r.status_code == 200, r.text
    assert [c["method"] for c in FakeModel.calls] == ["zero_shot"]


def test_invalid_base64_is_400(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": "not base64!!"})
    assert r.status_code == 400
    assert r.json() == {"detail": "Invalid base64 ref_wav_b64"}
    assert FakeModel.calls == [] and FakeModel.load_args == []


def test_empty_input_is_422(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 422
    assert FakeModel.calls == []


def test_speed_out_of_range_is_422(server):
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "x", "ref_wav_b64": _ref_b64(), "speed": 5.0})
    assert r.status_code == 422
    assert FakeModel.calls == []


def test_generation_error_does_not_leak_and_cleans_temp(server, monkeypatch):
    seen = {}

    def boom(self, tts_text, prompt_text, prompt_wav, stream=False, speed=1.0):
        seen["path"] = prompt_wav
        raise RuntimeError(f"secret failure at {prompt_wav}")
        yield  # pragma: no cover - make it a generator

    monkeypatch.setattr(FakeModel, "inference_zero_shot", boom)
    client = TestClient(server.app, raise_server_exceptions=False)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64(), "ref_text": "r"})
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
    assert r.json() == {"detail": "CosyVoice model is not installed"}
    assert missing not in r.text


def test_load_failure_is_503_without_path(server, monkeypatch, tmp_path):
    def bad_init(self, model_dir):
        raise RuntimeError(f"cannot read {model_dir}")

    monkeypatch.setattr(FakeModel, "__init__", bad_init)
    client = TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"input": "hola", "ref_wav_b64": _ref_b64()})
    assert r.status_code == 503
    assert r.json() == {"detail": "CosyVoice model failed to load"}
    assert str(tmp_path) not in r.text
    assert client.get("/health").json()["loaded_model"] is None


def test_train_lifecycle_saves_adapter_and_applies_at_inference(server_real_torch, tmp_path):
    import time

    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.linspace(-0.2, 0.2, 4800, dtype=np.float32), 24000)
    out_dir = tmp_path / "out_lora"

    client = TestClient(server_real_torch.app)
    r = client.post(
        "/train",
        json={
            "job_id": "cosy-job-1",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola mundo"}],
            "epochs": 4,
            "learning_rate": 1e-3,
            "output_dir": str(out_dir),
        },
    )
    assert r.status_code == 202, r.text
    data = r.json()
    assert data["job_id"] == "cosy-job-1"
    assert data["total_epochs"] == 4

    for _ in range(50):
        status = client.get("/train/cosy-job-1").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert status["status"] == "completed"
    assert status["stage"] == "completed"
    assert status["epoch"] == 4
    assert status["progress_pct"] == 100.0
    adapter_file = out_dir / "adapter.pt"
    meta_file = out_dir / "meta.json"
    assert adapter_file.is_file()
    assert meta_file.is_file()
    assert status["adapter_path"] == str(adapter_file)

    # Inference without adapter -> baseline weight sum
    r1 = client.post(
        "/v1/audio/speech",
        json={"input": "hola", "ref_wav_b64": _ref_b64(), "ref_text": "ref"},
    )
    assert r1.status_code == 200
    base_call = server_real_torch._FakeNNModel.calls[-1]
    assert base_call["active_adapter"] is None

    # Inference with adapter -> adapter applied
    r2 = client.post(
        "/v1/audio/speech",
        json={
            "input": "hola",
            "ref_wav_b64": _ref_b64(),
            "ref_text": "ref",
            "adapter_path": str(adapter_file),
        },
    )
    assert r2.status_code == 200
    adapted_call = server_real_torch._FakeNNModel.calls[-1]
    assert adapted_call["active_adapter"] == str(adapter_file)

    # Inference again without adapter -> restored to baseline
    r3 = client.post(
        "/v1/audio/speech",
        json={"input": "hola", "ref_wav_b64": _ref_b64(), "ref_text": "ref"},
    )
    assert r3.status_code == 200
    restored_call = server_real_torch._FakeNNModel.calls[-1]
    assert restored_call["active_adapter"] is None
    assert restored_call["weight_sum"] == pytest.approx(base_call["weight_sum"])


def test_train_validation_and_cancel_and_missing_adapter(server_real_torch, tmp_path):
    client = TestClient(server_real_torch.app)

    r_missing = client.post(
        "/train",
        json={
            "voice_id": "v1",
            "samples": [{"wav_path": str(tmp_path / "missing.wav"), "ref_text": "hola"}],
        },
    )
    assert r_missing.status_code == 400

    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(2400, dtype=np.float32), 24000)
    r_empty_text = client.post(
        "/train",
        json={
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "   "}],
        },
    )
    assert r_empty_text.status_code == 400

    assert client.get("/train/nope").status_code == 404
    assert client.delete("/train/nope").status_code == 404

    r_start = client.post(
        "/train",
        json={
            "job_id": "cancel-job",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola"}],
            "epochs": 500,
            "output_dir": str(tmp_path / "cancel_out"),
        },
    )
    assert r_start.status_code == 202
    r_del = client.delete("/train/cancel-job")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "cancelled"

    r_bad_adapter = client.post(
        "/v1/audio/speech",
        json={
            "input": "hola",
            "ref_wav_b64": _ref_b64(),
            "ref_text": "ref",
            "adapter_path": str(tmp_path / "no-such-adapter.pt"),
        },
    )
    assert r_bad_adapter.status_code == 400
