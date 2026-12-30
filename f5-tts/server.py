import base64
import gc
import io
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal, Optional

import soundfile as sf
import torch
import torchaudio
from f5_tts.api import F5TTS
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field


def _soundfile_load(uri: str, *args, **kwargs) -> tuple[torch.Tensor, int]:
    """Load audio via soundfile to avoid torchaudio>=2.9 torchcodec requirement."""
    data, sr = sf.read(uri, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), int(sr)


torchaudio.load = _soundfile_load

MODELS_DIR = Path(os.environ.get("F5_MODELS_DIR", "/models"))

app = FastAPI(title="f5-tts", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_tts_instance: Optional[F5TTS] = None


def _resolve_model_files(model_name: str) -> tuple[str, str]:
    """Return (ckpt_file, vocab_file) for the requested model name."""
    if model_name == "f5-spanish":
        ckpt = MODELS_DIR / "f5-spanish" / "model_1250000.safetensors"
        vocab = MODELS_DIR / "f5-spanish" / "vocab.txt"
        if not ckpt.is_file() or not vocab.is_file():
            raise HTTPException(
                status_code=500,
                detail=f"Missing f5-spanish model files at {MODELS_DIR / 'f5-spanish'}",
            )
        return str(ckpt), str(vocab)

    if model_name == "f5-en":
        en_dir = MODELS_DIR / "f5-en"
        if en_dir.is_dir():
            safetensors = sorted(en_dir.glob("*.safetensors"))
            pts = sorted(en_dir.glob("*.pt"))
            ckpt_path = safetensors[0] if safetensors else (pts[0] if pts else None)
            vocab_path = en_dir / "vocab.txt"
            if ckpt_path is not None:
                return str(ckpt_path), str(vocab_path) if vocab_path.is_file() else ""
        return "", ""

    raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")


def _get_or_load_model(model_name: str) -> F5TTS:
    """Return cached F5TTS instance, swapping models on CUDA if the model name changed."""
    global _loaded_model_name, _tts_instance
    if _tts_instance is not None and _loaded_model_name == model_name:
        return _tts_instance

    if _tts_instance is not None:
        del _tts_instance
        _tts_instance = None
        _loaded_model_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ckpt_file, vocab_file = _resolve_model_files(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _tts_instance = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )
    _loaded_model_name = model_name
    return _tts_instance


class SpeechRequest(BaseModel):
    model: Literal["f5-spanish", "f5-en"] = "f5-spanish"
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""
    nfe_step: int = Field(default=32, ge=1, le=128)
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    cross_fade_duration: float = Field(default=0.15, ge=0.0, le=2.0)


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {"status": "ok", "loaded_model": _loaded_model_name}


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest) -> Response:
    """Synthesize speech cloned from a base64-encoded reference WAV."""
    try:
        ref_bytes = base64.b64decode(req.ref_wav_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 ref_wav_b64: {exc}") from exc

    if not ref_bytes:
        raise HTTPException(status_code=400, detail="Empty ref_wav_b64 payload")

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(ref_bytes)
            tmp_path = tmp.name

        with _model_lock:
            tts = _get_or_load_model(req.model)
            t0 = time.perf_counter()
            wav, sr, _ = tts.infer(
                ref_file=tmp_path,
                ref_text=req.ref_text,
                gen_text=req.input,
                nfe_step=req.nfe_step,
                speed=req.speed,
                cross_fade_duration=req.cross_fade_duration,
            )
            gen_time_s = time.perf_counter() - t0
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    wav_bytes = buf.getvalue()

    duration_s = float(len(wav)) / float(sr) if sr > 0 else 0.0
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
