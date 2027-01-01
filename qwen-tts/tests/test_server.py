import base64
import importlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeQwenModel(torch.nn.Module):
    calls: list = []
    load_calls: list = []

    def __init__(self, model_id: str, device: str):
        super().__init__()
        FakeQwenModel.load_calls.append({"model_id": model_id, "device": device})
        self.talker = torch.nn.Linear(8, 8)
        self.gradient_checkpointing_enabled = False
        self._active_adapter = None
        self._active_gguf = None

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_enabled = True

    def synthesize(
        self,
        *,
        text: str,
        voice: str,
        language: str,
        speed: float,
        max_new_tokens: int,
        instructions: str | None,
        temperature: float | None,
        top_p: float | None,
        voice_entry: dict | None,
        adapter_path: str | None,
        gguf_path: str | None,
    ):
        FakeQwenModel.calls.append(
            {
                "text": text,
                "voice": voice,
                "language": language,
                "voice_entry": voice_entry,
                "active_adapter": adapter_path,
                "active_gguf": gguf_path,
                "weight_sum": float(self.talker.weight.detach().sum().item()),
            }
        )
        return np.zeros(4800, dtype=np.float32), 24000


@pytest.fixture
def qwen_server(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    sys.modules.pop("train_sft", None)
    FakeQwenModel.calls = []
    FakeQwenModel.load_calls = []

    train_mod = importlib.import_module("train_sft")
    monkeypatch.setattr(
        train_mod,
        "load_base_model",
        lambda model_id, device: FakeQwenModel(model_id, device),
    )
    server_mod = importlib.import_module("server")
    yield server_mod
    sys.modules.pop("server", None)
    sys.modules.pop("train_sft", None)


def _ref_b64() -> str:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_qwen_train_lifecycle_exports_adapter_and_gguf_and_applies_at_speech(qwen_server, tmp_path):
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.linspace(-0.2, 0.2, 4800, dtype=np.float32), 24000)
    out_dir = tmp_path / "qwen_sft_out"

    client = TestClient(qwen_server.app)
    r = client.post(
        "/train",
        json={
            "job_id": "qwen-job-1",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola mundo"}],
            "epochs": 3,
            "learning_rate": 1e-3,
            "output_dir": str(out_dir),
        },
    )
    assert r.status_code == 202, r.text
    assert r.json()["job_id"] == "qwen-job-1"

    status = {}
    for _ in range(50):
        status = client.get("/train/qwen-job-1").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert status["status"] == "completed"
    assert status["stage"] == "completed"
    assert status["epoch"] == 3
    assert status["total_epochs"] == 3
    assert status["progress_pct"] == 100.0
    assert status["eta_seconds"] == 0.0
    assert status["error"] is None

    adapter_file = out_dir / "adapter.pt"
    gguf_file = out_dir / "model.gguf"
    meta_file = out_dir / "meta.json"
    assert adapter_file.is_file()
    assert gguf_file.is_file()
    assert gguf_file.read_bytes()[:4] == b"GGUF"
    assert meta_file.is_file()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["batch_size"] == 1
    assert meta["gradient_checkpointing"] is True
    assert status["adapter_path"] == str(adapter_file)
    assert status["gguf_path"] == str(gguf_file)
    assert qwen_server._model_instance.gradient_checkpointing_enabled is True

    reg = client.post(
        "/v1/audio/voices",
        json={"name": "v1", "wav_b64": _ref_b64(), "ref_text": "hola mundo"},
    )
    assert reg.status_code == 200

    r_base = client.post(
        "/v1/audio/speech",
        json={"model": "qwen-tts", "voice": "v1", "input": "hola", "language": "Spanish"},
    )
    assert r_base.status_code == 200
    base_call = FakeQwenModel.calls[-1]
    assert base_call["active_adapter"] is None
    assert base_call["active_gguf"] is None
    assert base_call["voice_entry"]["name"] == "v1"

    r_adapted = client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen-tts",
            "voice": "v1",
            "input": "hola",
            "language": "Spanish",
            "adapter_path": str(adapter_file),
            "gguf_path": str(gguf_file),
        },
    )
    assert r_adapted.status_code == 200
    adapted_call = FakeQwenModel.calls[-1]
    assert adapted_call["active_adapter"] == str(adapter_file)
    assert adapted_call["active_gguf"] == str(gguf_file)

    r_restored = client.post(
        "/v1/audio/speech",
        json={"model": "qwen-tts", "voice": "v1", "input": "hola", "language": "Spanish"},
    )
    assert r_restored.status_code == 200
    restored_call = FakeQwenModel.calls[-1]
    assert restored_call["active_adapter"] is None
    assert restored_call["active_gguf"] is None
    assert restored_call["weight_sum"] == pytest.approx(base_call["weight_sum"])


def test_qwen_train_validation_cancel_and_missing_artifacts(qwen_server, tmp_path):
    client = TestClient(qwen_server.app)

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
            "job_id": "qwen-cancel-job",
            "voice_id": "v1",
            "samples": [{"wav_path": str(wav_path), "ref_text": "hola"}],
            "epochs": 500,
            "output_dir": str(tmp_path / "cancel_out"),
        },
    )
    assert r_start.status_code == 202
    r_del = client.delete("/train/qwen-cancel-job")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "cancelled"
    assert r_del.json()["stage"] == "cancelled"

    r_bad_adapter = client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen-tts",
            "voice": "v1",
            "input": "hola",
            "adapter_path": str(tmp_path / "nope.pt"),
        },
    )
    assert r_bad_adapter.status_code == 400

    bad_gguf = tmp_path / "bad.gguf"
    bad_gguf.write_bytes(b"NOPE")
    r_bad_gguf = client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen-tts",
            "voice": "v1",
            "input": "hola",
            "gguf_path": str(bad_gguf),
        },
    )
    assert r_bad_gguf.status_code == 400
