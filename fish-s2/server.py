"""Fish Audio S2 Pro GPU engine via s2.cpp CLI."""

import base64
import binascii
import io
import logging
import os
import subprocess
import tempfile
import threading
import time
from typing import Optional

import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

logger = logging.getLogger("fish-s2-server")

S2_BIN = os.environ.get("FISH_S2_BIN", "/usr/local/bin/s2")
MODEL_PATH = os.environ.get("FISH_S2_MODEL", "/models/fish-s2/s2-pro-q4_k_m.gguf")
TOKENIZER_PATH = os.environ.get("FISH_S2_TOKENIZER", "/models/fish-s2/tokenizer.json")
CUDA_DEVICE = os.environ.get("FISH_S2_CUDA_DEVICE", "0")
GPU_LAYERS = os.environ.get("FISH_S2_GPU_LAYERS", "99")
MODEL_NAME = "s2-pro-q4_k_m"

app = FastAPI(title="fish-s2", version="1.0.0")
_infer_lock = threading.Lock()


class SpeechRequest(BaseModel):
    model: str = MODEL_NAME
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = ""
    ref_text: str = ""
    language: str = "en"
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.8, gt=0.0, le=1.0)


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {"status": "ok", "loaded_model": MODEL_NAME}


def _decode_ref_wav(ref_wav_b64: str) -> str:
    """Decode base64 reference WAV into a temporary file and return its path."""
    try:
        ref_bytes = base64.b64decode(ref_wav_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 ref_wav_b64") from None
    if not ref_bytes:
        raise HTTPException(status_code=400, detail="Empty ref_wav_b64 payload")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(ref_bytes)
        return tmp.name


def _build_s2_cmd(req: SpeechRequest, out_path: str, ref_path: Optional[str]) -> list[str]:
    """Build the s2.cpp CLI command."""
    cmd = [
        S2_BIN,
        "-m", MODEL_PATH,
        "-t", TOKENIZER_PATH,
        "--text", req.input,
        "-o", out_path,
        "--cuda", str(CUDA_DEVICE),
        "--gpu-layers", str(GPU_LAYERS),
        "--temp", str(req.temperature),
        "--top-p", str(req.top_p),
    ]
    if ref_path is not None:
        cmd.extend(["--prompt-audio", ref_path])
        if req.ref_text:
            cmd.extend(["--prompt-text", req.ref_text])
    return cmd


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest) -> Response:
    """Synthesize speech using s2.cpp with optional reference audio cloning."""
    ref_path: Optional[str] = None
    out_path: Optional[str] = None
    try:
        if (req.ref_wav_b64 or "").strip():
            ref_path = _decode_ref_wav(req.ref_wav_b64.strip())

        out_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_tmp.close()
        out_path = out_tmp.name

        cmd = _build_s2_cmd(req, out_path, ref_path)
        t0 = time.perf_counter()
        with _infer_lock:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        gen_time_s = time.perf_counter() - t0

        if result.returncode != 0:
            logger.error("s2 failed (rc=%s): %s", result.returncode, result.stderr[-1000:])
            raise HTTPException(
                status_code=500,
                detail=f"s2 synthesis failed with exit code {result.returncode}",
            )

        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise HTTPException(status_code=500, detail="s2 produced no output WAV")

        with open(out_path, "rb") as f:
            wav_bytes = f.read()

        duration_s = 0.0
        try:
            data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
            if sr and sr > 0:
                duration_s = float(len(data)) / float(sr)
        except Exception:
            pass
    finally:
        for p in (ref_path, out_path):
            if p and os.path.exists(p):
                os.unlink(p)

    rtf = (gen_time_s / duration_s) if duration_s > 0 else 0.0
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration-S": f"{duration_s:.3f}",
            "X-Gen-Time-S": f"{gen_time_s:.3f}",
            "X-RTF": f"{rtf:.3f}",
        },
    )
