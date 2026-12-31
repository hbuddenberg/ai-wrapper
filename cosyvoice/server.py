"""CosyVoice 3 GPU engine — same HTTP contract as f5-tts/server.py and chatterbox/server.py.

API assumptions (FunAudioLLM/CosyVoice main branch, Fun-CosyVoice3-0.5B-2512):
- ``from cosyvoice.cli.cosyvoice import AutoModel``; ``AutoModel(model_dir=...)``.
- ``model.sample_rate`` is the output rate (24000 for CosyVoice 3).
- ``inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=False, speed=...)``,
  ``inference_cross_lingual(tts_text, prompt_wav, ...)`` and (optional)
  ``inference_instruct2(tts_text, instruct_text, prompt_wav, ...)`` are generators of
  dicts whose ``"tts_speech"`` tensor (shape (1, N)) is concatenated along time.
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

from cosyvoice.cli.cosyvoice import AutoModel

logger = logging.getLogger("cosyvoice-server")

MODEL_DIR = os.environ.get("COSYVOICE_MODEL_DIR", "/models/cosyvoice")
MODEL_NAME = "cosyvoice3"
DEFAULT_SR = 24000

app = FastAPI(title="cosyvoice", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_tts_instance: Optional[Any] = None


def _device() -> str:
    """Return the inference device from COSYVOICE_DEVICE or CUDA availability.

    AutoModel picks its device itself (CUDA when available); CUDA_VISIBLE_DEVICES=""
    is set for an explicit "cpu" so the choice is honoured.
    """
    env = os.environ.get("COSYVOICE_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_or_load_model() -> Any:
    """Return the cached CosyVoice model, loading it from MODEL_DIR on first use."""
    global _loaded_model_name, _tts_instance
    if _tts_instance is not None:
        return _tts_instance
    if not os.path.isdir(MODEL_DIR):
        raise HTTPException(status_code=503, detail="CosyVoice model is not installed")
    if _device() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        _tts_instance = AutoModel(model_dir=MODEL_DIR)
    except Exception:
        logger.exception("cosyvoice model load failed")
        _tts_instance = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="CosyVoice model failed to load") from None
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


COSY3_PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def _cosy3_conditioned(prefix: str, text: str) -> str:
    """CosyVoice3 asserts <|endofprompt|> is present in text or prompt_text."""
    if "<|endofprompt|>" in text:
        return text
    return prefix + text


def _run_inference(tts: Any, req: "SpeechRequest", prompt_wav: str) -> np.ndarray:
    """Select instruct2 / zero-shot / cross-lingual and concatenate the yielded chunks."""
    instruct = (req.instruct or "").strip()
    if instruct and hasattr(tts, "inference_instruct2"):
        instruct_text = instruct if "<|endofprompt|>" in instruct else f"You are a helpful assistant. {instruct}<|endofprompt|>"
        chunks = tts.inference_instruct2(req.input, instruct_text, prompt_wav, stream=False, speed=req.speed)
    elif req.ref_text.strip():
        prompt_text = _cosy3_conditioned(COSY3_PROMPT_PREFIX, req.ref_text.strip())
        chunks = tts.inference_zero_shot(req.input, prompt_text, prompt_wav, stream=False, speed=req.speed)
    else:
        tts_text = _cosy3_conditioned(COSY3_PROMPT_PREFIX, req.input)
        chunks = tts.inference_cross_lingual(tts_text, prompt_wav, stream=False, speed=req.speed)
    parts = [_to_mono_numpy(chunk["tts_speech"]) for chunk in chunks]
    if not parts:
        raise RuntimeError("model produced no audio")
    return np.concatenate(parts)


class SpeechRequest(BaseModel):
    model: str = MODEL_NAME
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""  # empty -> cross-lingual cloning (no transcript of the reference)
    language: str = "es"  # accepted for contract compatibility; CosyVoice infers it from the text
    instruct: Optional[str] = None  # style instruction, used via inference_instruct2 when available
    speed: float = Field(default=1.0, ge=0.1, le=3.0)
    stream: bool = False  # accepted; the server always returns one complete WAV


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

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(ref_bytes)
            tmp_path = tmp.name

        with _model_lock:
            tts = _get_or_load_model()
            t0 = time.perf_counter()
            try:
                audio = _run_inference(tts, req, tmp_path)
            except Exception:
                logger.exception("cosyvoice generation failed")
                raise HTTPException(status_code=500, detail="Speech generation failed") from None
            gen_time_s = time.perf_counter() - t0
            sr = int(getattr(tts, "sample_rate", DEFAULT_SR) or DEFAULT_SR)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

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
