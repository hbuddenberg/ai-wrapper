import base64
import gc
import io
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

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

LANGUAGE_TO_DIR = {
    "es": "f5-spanish",
    "en": "f5-en",
    "zh": "f5-en",
    "de": "f5-de",
    "fr": "f5-fr",
    "ja": "f5-ja",
    "ru": "f5-ru",
}
_SAFE_MODEL_DIR_RE = re.compile(r"^f5-[a-z0-9-]+$")
DEFAULT_ARCH = "F5TTS_v1_Base"
DEFAULT_CKPT = "model_1250000.safetensors"
DEFAULT_VOCAB = "vocab.txt"

app = FastAPI(title="f5-tts", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_name: Optional[str] = None
_tts_instance: Optional[F5TTS] = None


def _resolve_model_dir_name(model_name: str, language: Optional[str] = None) -> str:
    """Resolve a requested model name (+ optional language) to a /models/<dir> name."""
    if model_name == "f5-tts":
        lang = (language or "es").strip().lower()
        target = LANGUAGE_TO_DIR.get(lang)
        if not target:
            raise HTTPException(status_code=400, detail=f"Unsupported language for f5-tts: {language!r}")
        return target
    if _SAFE_MODEL_DIR_RE.match(model_name):
        return model_name
    raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")


def _resolve_inside(model_dir: Path, rel_path: str) -> Path:
    """Resolve a relative path inside model_dir, rejecting path traversal."""
    root = model_dir.resolve()
    candidate = (model_dir / rel_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(status_code=400, detail=f"Invalid model file path: {rel_path!r}")
    return candidate


def _resolve_model_files(model_dir_name: str) -> tuple[str, str, str]:
    """Return (arch, ckpt_file, vocab_file) for the resolved model directory."""
    model_dir = MODELS_DIR / model_dir_name
    if not model_dir.is_dir():
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_dir_name!r} is not installed at {model_dir}",
        )

    arch = DEFAULT_ARCH
    ckpt_rel = DEFAULT_CKPT
    vocab_rel = DEFAULT_VOCAB

    meta_path = model_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail=f"Invalid meta.json in {model_dir}: {exc}") from exc
        arch = str(meta.get("arch") or DEFAULT_ARCH)
        ckpt_rel = str(meta.get("ckpt") or DEFAULT_CKPT)
        vocab_rel = str(meta.get("vocab") or DEFAULT_VOCAB)

    ckpt_path = _resolve_inside(model_dir, ckpt_rel)
    vocab_path = _resolve_inside(model_dir, vocab_rel)
    if not ckpt_path.is_file() or not vocab_path.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Missing model files for {model_dir_name!r} at {model_dir}",
        )
    return arch, str(ckpt_path), str(vocab_path)


def _get_or_load_model(model_name: str, language: Optional[str] = None) -> F5TTS:
    """Return cached F5TTS instance, swapping models on CUDA if the resolved model changed."""
    global _loaded_model_name, _tts_instance
    resolved_dir = _resolve_model_dir_name(model_name, language)
    if _tts_instance is not None and _loaded_model_name == resolved_dir:
        return _tts_instance

    if _tts_instance is not None:
        del _tts_instance
        _tts_instance = None
        _loaded_model_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    arch, ckpt_file, vocab_file = _resolve_model_files(resolved_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _tts_instance = F5TTS(
        model=arch,
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )
    _loaded_model_name = resolved_dir
    return _tts_instance


class SpeechRequest(BaseModel):
    model: str = "f5-spanish"
    language: Optional[str] = None
    input: str = Field(..., min_length=1)
    ref_wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""
    nfe_step: int = Field(default=32, ge=1, le=128)
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    cross_fade_duration: float = Field(default=0.15, ge=0.0, le=2.0)
    cfg_strength: float = Field(default=2.0, ge=0.5, le=5.0)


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
            tts = _get_or_load_model(req.model, req.language)
            t0 = time.perf_counter()
            wav, sr, _ = tts.infer(
                ref_file=tmp_path,
                ref_text=req.ref_text,
                gen_text=req.input,
                nfe_step=req.nfe_step,
                speed=req.speed,
                cross_fade_duration=req.cross_fade_duration,
                cfg_strength=req.cfg_strength,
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
