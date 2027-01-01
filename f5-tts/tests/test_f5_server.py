import base64
import importlib
import io
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeF5TTS:
    calls: list = []
    init_calls: list = []

    def __init__(self, model, ckpt_file, vocab_file, device):
        FakeF5TTS.init_calls.append(
            {
                "model": model,
                "ckpt_file": ckpt_file,
                "vocab_file": vocab_file,
                "device": device,
            }
        )
        self.ema_model = torch.nn.Linear(8, 8)
        self._active_adapter = None

    def infer(
        self,
        ref_file,
        ref_text,
        gen_text,
        nfe_step=32,
        speed=1.0,
        cross_fade_duration=0.15,
        cfg_strength=2.0,
    ):
        FakeF5TTS.calls.append(
            {
                "ref_file": ref_file,
                "ref_text": ref_text,
                "gen_text": gen_text,
                "active_adapter": self._active_adapter,
                "weight_sum": float(self.ema_model.weight.detach().sum().item()),
            }
        )
        return np.zeros(4800, dtype=np.float32), 24000, None


@pytest.fixture
def f5_server(monkeypatch, tmp_path):
    model_dir = tmp_path / "f5-spanish"
    model_dir.mkdir(parents=True)
    (model_dir / "model_1250000.safetensors").write_bytes(b"ckpt")
    (model_dir / "vocab.txt").write_text("a\nb\n", encoding="utf-8")

    fake_torchaudio = types.ModuleType("torchaudio")
    fake_f5_pkg = types.ModuleType("f5_tts")
    fake_f5_api = types.ModuleType("f5_tts.api")
    fake_f5_api.F5TTS = FakeF5TTS
    fake_f5_pkg.api = fake_f5_api

    monkeypatch.setitem(sys.modules, "torchaudio", fake_torchaudio)
    monkeypatch.setitem(sys.modules, "f5_tts", fake_f5_pkg)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_f5_api)
    monkeypatch.setenv("F5_MODELS_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeF5TTS.calls = []
    FakeF5TTS.init_calls = []
    mod = importlib.import_module("server")
    yield mod
    sys.modules.pop("server", None)


def _ref_b64() -> str:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def test_f5_train_lifecycle_saves_adapter_and_applies_at_inference(f5_server, tmp_path):
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.linspace(-0.2, 0.2, 4800, dtype=np.float32), 24000)
    out_dir = tmp_path / "f5_lora_out"

    client = TestClient(f5_server.app)
    r = client.post(
        "/train",
        json={
            "job_id": "f5-job-1",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola mundo"}],
            "epochs": 4,
            "learning_rate": 1e-3,
            "output_dir": str(out_dir),
        },
    )
    assert r.status_code == 202, r.text
    assert r.json()["job_id"] == "f5-job-1"

    for _ in range(50):
        status = client.get("/train/f5-job-1").json()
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

    r1 = client.post(
        "/v1/audio/speech",
        json={"model": "f5-tts", "language": "es", "input": "hola", "ref_wav_b64": _ref_b64()},
    )
    assert r1.status_code == 200
    base_call = FakeF5TTS.calls[-1]
    assert base_call["active_adapter"] is None

    r2 = client.post(
        "/v1/audio/speech",
        json={
            "model": "f5-tts",
            "language": "es",
            "input": "hola",
            "ref_wav_b64": _ref_b64(),
            "adapter_path": str(adapter_file),
        },
    )
    assert r2.status_code == 200
    adapted_call = FakeF5TTS.calls[-1]
    assert adapted_call["active_adapter"] == str(adapter_file)

    r3 = client.post(
        "/v1/audio/speech",
        json={"model": "f5-tts", "language": "es", "input": "hola", "ref_wav_b64": _ref_b64()},
    )
    assert r3.status_code == 200
    restored_call = FakeF5TTS.calls[-1]
    assert restored_call["active_adapter"] is None
    assert restored_call["weight_sum"] == pytest.approx(base_call["weight_sum"])


def test_f5_train_validation_and_cancel_and_missing_adapter(f5_server, tmp_path):
    client = TestClient(f5_server.app)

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
            "job_id": "f5-cancel-job",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola"}],
            "epochs": 500,
            "output_dir": str(tmp_path / "cancel_out"),
        },
    )
    assert r_start.status_code == 202
    r_del = client.delete("/train/f5-cancel-job")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "cancelled"

    r_bad_adapter = client.post(
        "/v1/audio/speech",
        json={
            "model": "f5-tts",
            "language": "es",
            "input": "hola",
            "ref_wav_b64": _ref_b64(),
            "adapter_path": str(tmp_path / "no-such-adapter.pt"),
        },
    )
    assert r_bad_adapter.status_code == 400
