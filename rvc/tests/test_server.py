"""Unit tests for the RVC v2 FastAPI + WebSocket + async training server."""

import importlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    """Deterministic in-memory stand-in for RVCInferenceEngine."""

    init_calls: list[tuple[str, str]] = []
    load_calls: list[tuple[str, str | None]] = []
    convert_chunk_calls: list[dict] = []

    def __init__(self, model_dir: str, device: str = "cpu") -> None:
        FakeEngine.init_calls.append((model_dir, device))

    def load_model(self, model_path: str, index_path: str | None = None) -> dict:
        FakeEngine.load_calls.append((model_path, index_path))
        return {"model_path": model_path, "index_path": index_path}

    def convert_chunk(
        self,
        source_16k: np.ndarray,
        model_path: str,
        index_path: str | None = None,
        pitch_shift: float = 0.0,
        index_rate: float = 0.75,
        protect: float = 0.33,
        f0_method: str = "fcpe",
        target_sr: int = 16000,
    ) -> np.ndarray:
        FakeEngine.convert_chunk_calls.append(
            {
                "len": len(source_16k),
                "model_path": model_path,
                "index_path": index_path,
                "pitch_shift": pitch_shift,
                "index_rate": index_rate,
                "protect": protect,
                "f0_method": f0_method,
                "target_sr": target_sr,
            }
        )
        t = np.arange(len(source_16k), dtype=np.float32) / float(target_sr)
        return 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)


class FakeTrainer:
    """Deterministic background trainer stand-in for RVCTrainer."""

    started_jobs: list = []
    hold_event: threading.Event | None = None

    def __init__(self, model_dir: str, device: str = "cpu") -> None:
        self.model_dir = model_dir
        self.device = device

    def start_job(self, job) -> None:
        FakeTrainer.started_jobs.append(job)

        def _worker():
            job.status = "running"
            job.stage = "training"
            if FakeTrainer.hold_event is not None:
                while not job.cancel_event.is_set() and not FakeTrainer.hold_event.is_set():
                    time.sleep(0.01)
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.stage = "cancelled"
                return
            out_dir = Path(job.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            model_p = out_dir / "model.pth"
            index_p = out_dir / "added.index"
            model_p.write_bytes(b"fake-rvc-pth")
            index_p.write_bytes(b"fake-faiss-index")
            job.epoch = job.total_epochs
            job.loss = 0.042
            job.eta_seconds = 0.0
            job.progress_pct = 100.0
            job.model_path = str(model_p)
            job.index_path = str(index_p)
            job.status = "completed"
            job.stage = "completed"

        threading.Thread(target=_worker, daemon=True).start()


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("RVC_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("RVC_DEVICE", "cpu")
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("server", None)
    FakeEngine.init_calls = []
    FakeEngine.load_calls = []
    FakeEngine.convert_chunk_calls = []
    FakeTrainer.started_jobs = []
    FakeTrainer.hold_event = None
    mod = importlib.import_module("server")
    monkeypatch.setattr(mod, "RVCInferenceEngine", FakeEngine)
    monkeypatch.setattr(mod, "RVCTrainer", FakeTrainer)
    yield mod
    sys.modules.pop("server", None)


def _write_wav(path: Path, duration_s: float = 0.5, sr: int = 16000) -> Path:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sf.write(path, 0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr, format="WAV")
    return path


def test_health_and_ws_live_conversion(server, tmp_path):
    client = TestClient(server.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_loaded": False,
        "device": "cpu",
        "active_training_jobs": 0,
    }

    # Missing model_path -> error JSON + close 1008
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"model_path": str(tmp_path / "missing.pth")}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"
        assert "not found" in err["detail"].lower()

    model_p = tmp_path / "model.pth"
    index_p = tmp_path / "added.index"
    model_p.write_bytes(b"pth")
    index_p.write_bytes(b"idx")

    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(
            json.dumps(
                {
                    "model_path": str(model_p),
                    "index_path": str(index_p),
                    "pitch_shift": 3.0,
                    "index_rate": 0.6,
                    "protect": 0.33,
                    "f0_method": "fcpe",
                    "sample_rate": 16000,
                    "chunk_ms": 120,
                    "overlap_ms": 40,
                    "emit_metrics": True,
                }
            )
        )
        ws.send_text(json.dumps({"type": "ping"}))
        assert json.loads(ws.receive_text()) == {"type": "pong"}

        # 120 ms at 16 kHz = 1920 samples -> 3840 bytes PCM16
        pcm_in = (np.ones(1920, dtype=np.int16) * 1000).tobytes()
        ws.send_bytes(pcm_in)
        out_bytes = ws.receive_bytes()
        assert len(out_bytes) == 3840
        metrics = json.loads(ws.receive_text())
        assert metrics["type"] == "metrics"
        assert metrics["samples"] == 1920

        ws.send_text(json.dumps({"type": "flush"}))
        assert json.loads(ws.receive_text()) == {"type": "flushed"}

    assert FakeEngine.load_calls == [(str(model_p), str(index_p))]
    assert FakeEngine.convert_chunk_calls[-1]["pitch_shift"] == 3.0
    assert FakeEngine.convert_chunk_calls[-1]["index_rate"] == 0.6
    assert FakeEngine.convert_chunk_calls[-1]["protect"] == 0.33
    assert FakeEngine.convert_chunk_calls[-1]["f0_method"] == "fcpe"
    assert client.get("/health").json()["model_loaded"] is True


def test_train_lifecycle_and_cancel(server, tmp_path):
    client = TestClient(server.app)
    wav_path = _write_wav(tmp_path / "sample.wav")
    out_dir = tmp_path / "out_rvc"

    # Missing input WAV -> 400
    bad = client.post(
        "/train",
        json={"voice_id": "v1", "input_wavs": [str(tmp_path / "nope.wav")]},
    )
    assert bad.status_code == 400

    # Unknown job -> 404
    assert client.get("/train/nonexistent").status_code == 404
    assert client.delete("/train/nonexistent").status_code == 404

    # Successful training lifecycle
    r = client.post(
        "/train",
        json={
            "voice_id": "v1",
            "input_wavs": [str(wav_path)],
            "output_dir": str(out_dir),
            "epochs": 50,
            "batch_size": 4,
        },
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    final = None
    for _ in range(50):
        st = client.get(f"/train/{job_id}")
        assert st.status_code == 200
        final = st.json()
        if final["status"] == "completed":
            break
        time.sleep(0.02)

    assert final is not None
    assert final["status"] == "completed"
    assert final["stage"] == "completed"
    assert final["epoch"] == 50
    assert final["total_epochs"] == 50
    assert final["loss"] == 0.042
    assert final["progress_pct"] == 100.0
    assert final["model_path"] == str(out_dir / "model.pth")
    assert final["index_path"] == str(out_dir / "added.index")
    assert (out_dir / "model.pth").is_file()
    assert (out_dir / "added.index").is_file()

    # Cancellation lifecycle
    FakeTrainer.hold_event = threading.Event()
    r2 = client.post(
        "/train",
        json={
            "voice_id": "v2",
            "input_wavs": [str(wav_path)],
            "output_dir": str(tmp_path / "out_v2"),
            "epochs": 100,
        },
    )
    assert r2.status_code == 202
    job2 = r2.json()["job_id"]
    del_resp = client.delete(f"/train/{job2}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "cancelled"
    assert FakeTrainer.started_jobs[-1].cancel_event.is_set()


def test_ws_live_midstream_config_updates_params(server, tmp_path):
    model_p = tmp_path / "model.pth"
    model_p.write_bytes(b"pth")

    client = TestClient(server.app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(
            json.dumps(
                {
                    "model_path": str(model_p),
                    "pitch_shift": 2.0,
                    "index_rate": 0.75,
                    "protect": 0.33,
                    "sample_rate": 16000,
                    "chunk_ms": 120,
                    "overlap_ms": 40,
                    "emit_metrics": False,
                }
            )
        )
        pcm_in = (np.ones(1920, dtype=np.int16) * 1000).tobytes()
        ws.send_bytes(pcm_in)
        assert len(ws.receive_bytes()) == 3840

        ws.send_text(
            json.dumps(
                {
                    "type": "config",
                    "pitch_shift": -4.0,
                    "index_rate": 0.25,
                    "protect": 0.1,
                }
            )
        )
        ws.send_bytes(pcm_in)
        assert len(ws.receive_bytes()) == 3840

        # Invalid config value returns an error frame without dropping the stream
        ws.send_text(json.dumps({"type": "config", "index_rate": "bad"}))
        err = json.loads(ws.receive_text())
        assert err["type"] == "error"

    assert len(FakeEngine.convert_chunk_calls) == 2
    assert FakeEngine.convert_chunk_calls[0]["pitch_shift"] == 2.0
    assert FakeEngine.convert_chunk_calls[0]["index_rate"] == 0.75
    assert FakeEngine.convert_chunk_calls[0]["protect"] == 0.33
    assert FakeEngine.convert_chunk_calls[1]["pitch_shift"] == -4.0
    assert FakeEngine.convert_chunk_calls[1]["index_rate"] == 0.25
    assert FakeEngine.convert_chunk_calls[1]["protect"] == 0.1
