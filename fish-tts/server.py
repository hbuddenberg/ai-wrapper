"""Fish Speech / OpenAudio GPU engine — same HTTP contract as f5-tts/server.py.

Default target is OpenAudio S1-mini (0.5B, fits the RTX 3060 12 GB). Fish Audio
S2-Pro needs >= 24 GB VRAM and does not fit this host. Both are non-commercial
licensed (see README.md).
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

logger = logging.getLogger("fish-tts-server")

try:
    from fish_speech.inference_engine import TTSInferenceEngine
    from fish_speech.models.dac.inference import load_model as load_decoder_model
    from fish_speech.models.text2semantic import inference as _t2s_inference
    from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

    # Upstream names it launch_thread_safe_queue; accept the alternative name too.
    _launch_llama_queue = getattr(_t2s_inference, "launch_thread_safe_queue", None) or getattr(
        _t2s_inference, "launch_thread_semaphore"
    )
    FISH_AVAILABLE = True
except (ImportError, AttributeError):  # package missing or incompatible in this image
    TTSInferenceEngine = None
    load_decoder_model = None
    ServeReferenceAudio = None
    ServeTTSRequest = None
    _launch_llama_queue = None
    FISH_AVAILABLE = False

MODEL_DIR = os.environ.get("FISH_MODEL_DIR", "/models/fish-tts")
MODEL_NAME = os.environ.get("FISH_MODEL_NAME", "openaudio-s1-mini")
DECODER_CONFIG = os.environ.get("FISH_DECODER_CONFIG", "modded_dac_vq")
DECODER_CKPT_NAME = os.environ.get("FISH_DECODER_CKPT", "codec.pth")
DEFAULT_SR = 44100

app = FastAPI(title="fish-tts", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_engine: Optional[Any] = None


def _device() -> str:
    """Return the inference device from FISH_DEVICE or CUDA availability."""
    env = os.environ.get("FISH_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_or_load_engine() -> Any:
    """Return the cached TTSInferenceEngine, loading it from MODEL_DIR on first use."""
    global _loaded_model_name, _engine
    if _engine is not None:
        return _engine
    if not FISH_AVAILABLE:
        raise HTTPException(status_code=503, detail="Fish/OpenAudio engine is not available in this image")
    decoder_ckpt = os.path.join(MODEL_DIR, DECODER_CKPT_NAME)
    if not os.path.isdir(MODEL_DIR) or not os.path.isfile(decoder_ckpt):
        raise HTTPException(status_code=503, detail="Fish/OpenAudio model is not installed")
    device = _device()
    precision = torch.float16
    try:
        llama_queue = _launch_llama_queue(
            checkpoint_path=MODEL_DIR, device=device, precision=precision, compile=False
        )
        decoder_model = load_decoder_model(
            config_name=DECODER_CONFIG, checkpoint_path=decoder_ckpt, device=device
        )
        _engine = TTSInferenceEngine(
            llama_queue=llama_queue, decoder_model=decoder_model, precision=precision, compile=False
        )
    except Exception:
        logger.exception("fish model load failed")
        _engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="Fish/OpenAudio model failed to load") from None
    _loaded_model_name = MODEL_NAME
    return _engine


def _to_mono_numpy(wav: Any) -> np.ndarray:
    """Convert a model output (tensor or array, (N,), (1, N) or (C, N)) to 1-D float32."""
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1) if 1 in arr.shape else arr.mean(axis=0)
    return arr


def _collect_audio(results: Any) -> tuple[np.ndarray, int]:
    """Collect engine.inference() results into (mono audio, sample_rate).

    Prefers the 'final' result; falls back to concatenating 'segment' chunks.
    Raises RuntimeError on an 'error' result or when no audio was produced.
    """
    segments: list[np.ndarray] = []
    final: Optional[np.ndarray] = None
    sr = DEFAULT_SR
    for result in results:
        code = getattr(result, "code", None)
        if code == "error":
            raise RuntimeError(str(getattr(result, "error", "fish inference error")))
        audio = getattr(result, "audio", None)
        if audio is None or code not in ("segment", "final"):
            continue
        rate, chunk = audio
        sr = int(rate or sr)
        if code == "final":
            final = _to_mono_numpy(chunk)
        else:
            segments.append(_to_mono_numpy(chunk))
    if final is None:
        if not segments:
            raise RuntimeError("fish inference produced no audio")
        final = np.concatenate(segments)
    return final, sr


class SpeechRequest(BaseModel):
    model: str = MODEL_NAME
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""  # transcript of the reference; required by Fish for cloning
    language: str = "es"  # accepted for contract compatibility; Fish auto-detects language
    instruct: Optional[str] = None  # accepted for contract compatibility; unused
    speed: float = Field(default=1.0, ge=0.1, le=3.0)  # accepted but ignored: no speed arg in Fish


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
        try:
            sf.info(tmp_path)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid reference audio") from None

        with _model_lock:
            engine = _get_or_load_engine()
            references = (
                [ServeReferenceAudio(audio=ref_bytes, text=req.ref_text)] if req.ref_text else []
            )
            t0 = time.perf_counter()
            try:
                tts_req = ServeTTSRequest(
                    text=req.input,
                    references=references,
                    reference_id=None,
                    format="wav",
                    max_new_tokens=1024,
                    chunk_length=200,
                    top_p=0.8,
                    repetition_penalty=1.1,
                    temperature=0.8,
                    streaming=False,
                )
                audio, sr = _collect_audio(engine.inference(tts_req))
            except Exception:
                logger.exception("fish generation failed")
                raise HTTPException(status_code=500, detail="Speech generation failed") from None
            gen_time_s = time.perf_counter() - t0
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
