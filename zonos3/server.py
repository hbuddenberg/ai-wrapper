"""ZONOS3-Mini (Zyphra, Apache-2.0) GPU engine — same HTTP contract as f5-tts/server.py.

800M total / ~100M active parameters, 43 languages (Spanish included), 44.1 kHz,
voice cloning from a reference clip or a preset voice under /models/zonos3/voices.
"""

import base64
import binascii
import gc
import io
import logging
import os
import re
import tempfile
import threading
import time
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from safetensors.torch import load_file as _load_safetensors
from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration

logger = logging.getLogger("zonos3-server")

MODEL_DIR = os.environ.get("ZONOS3_MODEL_DIR", "/models/zonos3")
MODEL_NAME = "zonos3-mini"
DEFAULT_SR = 44100
_VOICE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
# ISO-639-1 codes for the documented 43 ZONOS3-Mini languages.
SUPPORTED_LANGUAGES = frozenset({
    "en", "es", "fr", "de", "it", "pt", "nl", "el", "sv", "da", "no", "fi",
    "pl", "cs", "sk", "hu", "ro", "bg", "ru", "uk", "tr", "ar", "he", "ka",
    "zh", "ja", "ko", "vi", "id", "ms", "th", "tl", "hi", "bn", "ta", "te",
    "mr", "gu", "kn", "ml", "pa", "or", "ur",
})

app = FastAPI(title="zonos3", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_processor: Optional[Any] = None
_model: Optional[Any] = None


def _device() -> str:
    """Return the inference device from ZONOS3_DEVICE or CUDA availability."""
    env = os.environ.get("ZONOS3_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_language(language: str) -> str:
    """Normalize an ISO code (e.g. 'es', 'es-MX' -> 'es'); 400 if unsupported."""
    lang = (language or "en").strip().lower().replace("_", "-")
    base = lang.split("-", 1)[0]
    if base in SUPPORTED_LANGUAGES:
        return base
    raise HTTPException(status_code=400, detail=f"Unsupported language for zonos3: {language!r}")


def _get_or_load_model() -> tuple[Any, Any]:
    """Return cached (processor, model), loading them from MODEL_DIR on first use."""
    global _loaded_model_name, _processor, _model
    if _processor is not None and _model is not None:
        return _processor, _model
    if not os.path.isdir(MODEL_DIR):
        raise HTTPException(status_code=503, detail="ZONOS3 model is not installed")
    try:
        device = _device()
        processor = AutoProcessor.from_pretrained(MODEL_DIR)
        model = Zonos3MiniForConditionalGeneration.from_pretrained(MODEL_DIR)
        if hasattr(model, "to"):
            model = model.to(device)
    except Exception:
        logger.exception("zonos3 model load failed")
        _processor = None
        _model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="ZONOS3 model failed to load") from None
    _processor, _model = processor, model
    _loaded_model_name = MODEL_NAME
    return _processor, _model


def _load_preset_codes(voice: str) -> Any:
    """Load codes from /models/zonos3/voices/<voice>.safetensors (400/404 on problems)."""
    name = (voice or "").strip()
    if not _VOICE_RE.match(name):
        raise HTTPException(status_code=400, detail="Invalid voice name")
    path = os.path.join(MODEL_DIR, "voices", f"{name}.safetensors")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Preset voice {name!r} not found")
    try:
        data = _load_safetensors(path)
    except Exception:
        logger.exception("zonos3 preset voice load failed")
        raise HTTPException(status_code=500, detail="Preset voice load failed") from None
    codes = data.get("codes") if isinstance(data, dict) else None
    if codes is None:
        raise HTTPException(status_code=500, detail="Preset voice has no codes")
    return codes


class SpeechRequest(BaseModel):
    model: str = MODEL_NAME
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = ""
    ref_text: str = ""  # accepted for contract compatibility; ZONOS3 does not use it
    language: str = "en"
    voice: Optional[str] = None  # preset voice name from /models/zonos3/voices
    instruct: Optional[str] = None  # accepted but not used by this runtime
    speed: float = Field(default=1.0, gt=0.1, le=3.0)  # accepted but ignored
    seed: Optional[int] = None


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {"status": "ok", "loaded_model": _loaded_model_name}


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest) -> Response:
    """Synthesize speech cloned from a reference WAV or a preset voice."""
    if not (req.ref_wav_b64 or "").strip() and not (req.voice or "").strip():
        raise HTTPException(status_code=400, detail="Provide ref_wav_b64 or voice")

    language = _resolve_language(req.language)

    ref_path: Optional[str] = None
    out_path: Optional[str] = None
    try:
        codes = None
        if (req.ref_wav_b64 or "").strip():
            try:
                ref_bytes = base64.b64decode(req.ref_wav_b64, validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(status_code=400, detail="Invalid base64 ref_wav_b64") from None
            if not ref_bytes:
                raise HTTPException(status_code=400, detail="Empty ref_wav_b64 payload")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(ref_bytes)
                ref_path = tmp.name
        else:
            codes = _load_preset_codes(req.voice or "")

        with _model_lock:
            processor, model = _get_or_load_model()
            t0 = time.perf_counter()
            try:
                if req.seed is not None:
                    torch.manual_seed(int(req.seed))
                if ref_path is not None:
                    conversation = [{
                        "role": "user",
                        "content": [
                            {"type": "audio", "url": ref_path},
                            {"type": "text", "text": req.input},
                        ],
                    }]
                    processor_kwargs: dict[str, Any] = {"language": language}
                else:
                    conversation = [{
                        "role": "user",
                        "content": [
                            {"type": "audio"},
                            {"type": "text", "text": req.input},
                        ],
                    }]
                    processor_kwargs = {"language": language, "speaker_audio_codes": [codes]}

                inputs = processor.apply_chat_template(
                    conversation,
                    tokenize=True,
                    return_dict=True,
                    processor_kwargs=processor_kwargs,
                )
                dev = getattr(model, "device", None)
                if dev is not None and hasattr(inputs, "to"):
                    inputs = inputs.to(dev)
                outputs = model.generate(**inputs, return_dict_in_generate=True)
                audio = processor.decode(outputs.audio_sequences, outputs.sequences)
                out_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                out_tmp.close()
                out_path = out_tmp.name
                processor.save_audio(audio, out_path)
            except HTTPException:
                raise
            except Exception:
                logger.exception("zonos3 generation failed")
                raise HTTPException(status_code=500, detail="Speech generation failed") from None
            gen_time_s = time.perf_counter() - t0

        data, sr = sf.read(out_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data.reshape(-1)
        sr = int(sr or DEFAULT_SR)
    finally:
        for p in (ref_path, out_path):
            if p and os.path.exists(p):
                os.unlink(p)

    mono = np.asarray(mono, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, mono, sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    duration_s = float(len(mono)) / float(sr) if sr > 0 else 0.0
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
