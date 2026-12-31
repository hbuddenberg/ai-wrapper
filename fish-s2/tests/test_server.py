"""Unit tests for fish-s2/server.py."""

import base64
import io
import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server  # noqa: E402

client = TestClient(server.app)


def _make_wav_bytes(sr: int = 44100, duration_s: float = 0.1) -> bytes:
    samples = np.zeros(int(sr * duration_s), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "loaded_model": "s2-pro-q4_k_m"}


def test_invalid_base64_returns_400():
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Hello world", "ref_wav_b64": "not-valid-base64!!!"},
    )
    assert resp.status_code == 400


def test_speech_mocked_s2():
    wav_bytes = _make_wav_bytes()
    ref_b64 = base64.b64encode(wav_bytes).decode("ascii")

    def fake_run(cmd, capture_output=True, text=True, check=False):
        out_idx = cmd.index("-o") + 1
        out_path = cmd[out_idx]
        with open(out_path, "wb") as f:
            f.write(wav_bytes)
        assert "--gpu-layers" in cmd
        assert "99" in cmd
        assert "--prompt-audio" in cmd
        assert "--prompt-text" in cmd
        res = MagicMock()
        res.returncode = 0
        res.stderr = ""
        return res

    with patch.object(server.subprocess, "run", side_effect=fake_run):
        resp = client.post(
            "/v1/audio/speech",
            json={
                "input": "Hello from fish-s2",
                "ref_wav_b64": ref_b64,
                "ref_text": "Reference transcript",
            },
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.content == wav_bytes
