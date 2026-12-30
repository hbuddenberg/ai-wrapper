"""Chatterbox Multilingual GPU engine — same HTTP contract as f5-tts/server.py.

Every generated clip carries Resemble AI's Perth imperceptible watermark
(applied inside the chatterbox package; not optional).
"""

import base64
import binascii
import gc
import io
import logging
import os
import tempfile
import threading
import time
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

try:  # exposed by chatterbox.mtl_tts; fall back to the documented 23-language set
    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES as _PKG_LANGUAGES
except ImportError:  # pragma: no cover - depends on package version
    _PKG_LANGUAGES = None

logger = logging.getLogger("chatterbox-server")

MODEL_DIR = os.environ.get("CHATTERBOX_MODEL_DIR", "/models/chatterbox")
MODEL_NAME = "chatterbox-multilingual"
DEFAULT_SR = 24000

_FALLBACK_LANGUAGES = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}
SUPPORTED_LANGUAGES = set(_PKG_LANGUAGES) if _PKG_LANGUAGES else _FALLBACK_LANGUAGES

app = FastAPI(title="chatterbox", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_tts_instance: Optional[Any] = None


def _device() -> str:
    """Return the inference device from CHATTERBOX_DEVICE or CUDA availability."""
    env = os.environ.get("CHATTERBOX_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_language(language: str) -> str:
    """Normalize an ISO code (e.g. 'es', 'es-MX' -> 'es'); 400 if unsupported."""
    lang = (language or "").strip().lower().replace("_", "-")
    if lang in SUPPORTED_LANGUAGES:
        return lang
    base = lang.split("-", 1)[0]
    if base in SUPPORTED_LANGUAGES:
        return base
    raise HTTPException(status_code=400, detail=f"Unsupported language for chatterbox: {language!r}")


def _get_or_load_model() -> Any:
    """Return the cached multilingual model, loading it from MODEL_DIR on first use."""
    global _loaded_model_name, _tts_instance
    if _tts_instance is not None:
        return _tts_instance
    if not os.path.isdir(MODEL_DIR):
        raise HTTPException(status_code=503, detail="Chatterbox model is not installed")
    try:
        _tts_instance = ChatterboxMultilingualTTS.from_local(MODEL_DIR, _device())
    except Exception:
        logger.exception("chatterbox model load failed")
        _tts_instance = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="Chatterbox model failed to load") from None
    _loaded_model_name = MODEL_NAME
    return _tts_instance


def _to_mono_numpy(wav: Any) -> np.ndarray:
    """Convert a model output (torch tensor or array, shape (1, N) or (N,)) to 1-D float32."""
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1) if 1 in arr.shape else arr.mean(axis=0)
    return arr


class SpeechRequest(BaseModel):
    model: str = MODEL_NAME
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""  # accepted for contract compatibility; Chatterbox does not use it
    language: str = "es"
    exaggeration: float = Field(default=0.5, ge=0.0, le=2.0)
    cfg_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    speed: float = Field(default=1.0, gt=0.1, le=3.0)  # accepted but ignored: no speed arg in Chatterbox


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {"status": "ok", "loaded_model": _loaded_model_name}


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest) -> Response:
    """Synthesize speech cloned from a base64-encoded reference WAV."""
    try:
        ref_bytes = base64.b64decode(req.ref_wav_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 ref_wav_b64") from None

    if not ref_bytes:
        raise HTTPException(status_code=400, detail="Empty ref_wav_b64 payload")

    language_id = _resolve_language(req.language)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(ref_bytes)
            tmp_path = tmp.name

        with _model_lock:
            tts = _get_or_load_model()
            t0 = time.perf_counter()
            try:
                wav = tts.generate(
                    req.input,
                    language_id=language_id,
                    audio_prompt_path=tmp_path,
                    exaggeration=req.exaggeration,
                    cfg_weight=req.cfg_weight,
                    temperature=req.temperature,
                )
            except Exception:
                logger.exception("chatterbox generation failed")
                raise HTTPException(status_code=500, detail="Speech generation failed") from None
            gen_time_s = time.perf_counter() - t0
            sr = int(getattr(tts, "sr", DEFAULT_SR) or DEFAULT_SR)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    audio = _to_mono_numpy(wav)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    wav_bytes = buf.getvalue()

    duration_s = float(len(audio)) / float(sr) if sr > 0 else 0.0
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
