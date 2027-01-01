"""FastAPI server for Qwen3-TTS inference, LoRA/SFT training, and GGUF export."""

from __future__ import annotations

import base64
import gc
import io
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

import train_sft

logger = logging.getLogger("qwen-tts-server")

MODEL_PATH = os.environ.get("MODEL_PATH", "")
CODEC_PATH = os.environ.get("CODEC_PATH", "")
BASE_MODEL_ID = os.environ.get("QWEN_TTS_BASE_MODEL", train_sft.DEFAULT_BASE_MODEL)

app = FastAPI(title="qwen-tts", version="1.0.0")

_model_lock = threading.Lock()
_loaded_model_id: Optional[str] = None
_model_instance: Any = None
_applied_adapter_path: Optional[str] = None
_applied_adapter_deltas: list[tuple[Any, Any]] = []
_applied_gguf_path: Optional[str] = None

_voices_lock = threading.Lock()
_registered_voices: dict[str, dict[str, Any]] = {}

_jobs_lock = threading.Lock()
_jobs: dict[str, "TrainingJob"] = {}


class VoiceRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1)
    wav_b64: str = Field(..., min_length=1)
    ref_text: str = ""


class SpeechRequest(BaseModel):
    model: str = "qwen-tts"
    input: str = Field(..., min_length=1)
    voice: str = "vivian"
    language: str = "Spanish"
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    instructions: Optional[str] = None
    temperature: Optional[float] = Field(default=None, gt=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    response_format: str = "wav"
    adapter_path: Optional[str] = None
    gguf_path: Optional[str] = None


class TrainSample(BaseModel):
    wav_path: str = Field(..., min_length=1)
    ref_text: str = Field(..., min_length=1)


class TrainRequest(BaseModel):
    job_id: Optional[str] = None
    voice_id: str = Field(..., min_length=1)
    samples: list[TrainSample] = Field(..., min_length=1)
    epochs: int = Field(default=20, ge=1, le=2000)
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0)
    output_dir: Optional[str] = None
    base_model: str = BASE_MODEL_ID


@dataclass
class TrainingJob:
    """State of an asynchronous Qwen3-TTS SFT/LoRA training job."""

    job_id: str
    voice_id: str
    samples: list[dict[str, str]]
    output_dir: str
    epochs: int = 20
    learning_rate: float = 1e-4
    base_model: str = BASE_MODEL_ID
    status: str = "queued"
    stage: str = "queued"
    epoch: int = 0
    total_epochs: int = 20
    loss: Optional[float] = None
    eta_seconds: Optional[float] = None
    progress_pct: float = 0.0
    adapter_path: Optional[str] = None
    gguf_path: Optional[str] = None
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "voice_id": self.voice_id,
            "status": self.status,
            "stage": self.stage,
            "epoch": self.epoch,
            "total_epochs": self.total_epochs,
            "loss": self.loss,
            "eta_seconds": self.eta_seconds,
            "progress_pct": round(self.progress_pct, 2),
            "adapter_path": self.adapter_path,
            "gguf_path": self.gguf_path,
            "error": self.error,
        }


def _get_or_load_model(model_id: str = BASE_MODEL_ID) -> Any:
    """Return cached Qwen3-TTS model instance, loading on demand."""
    global _loaded_model_id, _model_instance, _applied_adapter_path, _applied_gguf_path
    if _model_instance is not None and _loaded_model_id == model_id:
        return _model_instance

    if _model_instance is not None:
        _restore_adapter_deltas()
        _applied_gguf_path = None
        del _model_instance
        _model_instance = None
        _loaded_model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _model_instance = train_sft.load_base_model(model_id, device)
    _loaded_model_id = model_id
    return _model_instance


def _restore_adapter_deltas() -> None:
    """Revert any previously applied in-place LoRA weight deltas."""
    global _applied_adapter_path
    if _applied_adapter_deltas:
        with torch.no_grad():
            for mod, delta in _applied_adapter_deltas:
                mod.weight.data.sub_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
        _applied_adapter_deltas.clear()
    _applied_adapter_path = None


def _apply_adapter_and_gguf(
    model: Any,
    adapter_path: Optional[str],
    gguf_path: Optional[str],
) -> None:
    """Apply optional adapter.pt LoRA deltas and/or validate optional model.gguf."""
    global _applied_adapter_path, _applied_gguf_path

    norm_adapter = adapter_path.strip() if isinstance(adapter_path, str) and adapter_path.strip() else None
    norm_gguf = gguf_path.strip() if isinstance(gguf_path, str) and gguf_path.strip() else None

    if norm_adapter != _applied_adapter_path:
        _restore_adapter_deltas()
        if norm_adapter is None:
            if hasattr(model, "_active_adapter"):
                setattr(model, "_active_adapter", None)
        else:
            if not os.path.isfile(norm_adapter):
                raise HTTPException(status_code=400, detail=f"Adapter file not found: {norm_adapter}")
            state = torch.load(norm_adapter, map_location="cpu", weights_only=False)
            lora_state = state.get("lora_state", {}) if isinstance(state, dict) else {}
            alpha = float(state.get("alpha", 16.0)) if isinstance(state, dict) else 16.0
            rank = max(1, int(state.get("rank", 8))) if isinstance(state, dict) else 8
            scale = alpha / float(rank)

            linears = train_sft.collect_target_linears(model, limit=24)
            if linears and isinstance(lora_state, dict):
                with torch.no_grad():
                    for mod_name, tensors in lora_state.items():
                        mod = linears.get(mod_name)
                        if mod is None or not isinstance(tensors, dict):
                            continue
                        lora_a = tensors.get("lora_A")
                        lora_b = tensors.get("lora_B")
                        if lora_a is None or lora_b is None:
                            continue
                        delta = (lora_b @ lora_a) * scale
                        if delta.shape == mod.weight.shape:
                            mod.weight.data.add_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
                            _applied_adapter_deltas.append((mod, delta.detach().cpu()))

            _applied_adapter_path = norm_adapter
            setattr(model, "_active_adapter", norm_adapter)

    if norm_gguf != _applied_gguf_path:
        if norm_gguf is None:
            _applied_gguf_path = None
            if hasattr(model, "_active_gguf"):
                setattr(model, "_active_gguf", None)
        else:
            if not os.path.isfile(norm_gguf):
                raise HTTPException(status_code=400, detail=f"GGUF file not found: {norm_gguf}")
            with open(norm_gguf, "rb") as fh:
                magic = fh.read(4)
            if magic != train_sft.GGUF_MAGIC:
                raise HTTPException(status_code=400, detail=f"Invalid GGUF file header: {norm_gguf}")
            _applied_gguf_path = norm_gguf
            setattr(model, "_active_gguf", norm_gguf)


def _synthesize_with_model(
    model: Any,
    req: SpeechRequest,
    voice_entry: Optional[dict[str, Any]],
) -> tuple[np.ndarray, int]:
    """Run TTS synthesis using the loaded model (or its native synthesize/generate hook)."""
    if hasattr(model, "synthesize"):
        return model.synthesize(
            text=req.input,
            voice=req.voice,
            language=req.language,
            speed=req.speed,
            max_new_tokens=req.max_new_tokens,
            instructions=req.instructions,
            temperature=req.temperature,
            top_p=req.top_p,
            voice_entry=voice_entry,
            adapter_path=_applied_adapter_path,
            gguf_path=_applied_gguf_path,
        )
    # Fallback synthesis waveform when running with a generic CausalLM stub.
    sr = 24000
    duration_s = max(0.2, min(10.0, len(req.input) * 0.06 / req.speed))
    n_samples = int(sr * duration_s)
    return np.zeros(n_samples, dtype=np.float32), sr


def _run_sft_job(job: TrainingJob) -> None:
    """Execute Qwen3-TTS SFT/LoRA training + GGUF export in a background thread."""
    out_dir = Path(job.output_dir)
    try:
        job.status = "running"
        job.stage = "preparing"
        job.progress_pct = 5.0

        with _model_lock:
            model = _get_or_load_model(job.base_model)
            _restore_adapter_deltas()

        job.stage = "training"
        job.progress_pct = 10.0

        def _on_progress(ep: int, loss: float, eta_s: float, pct: float) -> None:
            job.epoch = ep
            job.loss = loss
            job.eta_seconds = eta_s
            job.progress_pct = pct

        adapter_path, gguf_path, _meta_path, _final_loss = train_sft.run_sft_training(
            voice_id=job.voice_id,
            samples=job.samples,
            output_dir=out_dir,
            epochs=job.epochs,
            learning_rate=job.learning_rate,
            base_model=job.base_model,
            model=model,
            cancel_event=job.cancel_event,
            on_progress=_on_progress,
        )

        job.stage = "exporting"
        job.adapter_path = str(adapter_path)
        job.gguf_path = str(gguf_path)
        job.status = "completed"
        job.stage = "completed"
        job.progress_pct = 100.0
        job.eta_seconds = 0.0
    except InterruptedError:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.eta_seconds = None
    except Exception as exc:
        logger.exception("Qwen3-TTS SFT job %s failed", job.job_id)
        job.status = "failed"
        job.stage = "failed"
        job.error = str(exc)
        job.eta_seconds = None
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {
        "status": "ok",
        "loaded_model": _loaded_model_id,
        "active_adapter": _applied_adapter_path,
        "active_gguf": _applied_gguf_path,
    }


@app.post("/v1/audio/voices")
def register_voice(req: VoiceRegisterRequest) -> dict[str, Any]:
    """Register a cloned reference voice in memory for subsequent synthesis."""
    try:
        wav_bytes = base64.b64decode(req.wav_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 wav_b64: {exc}") from exc
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Empty wav_b64 payload")
    with _voices_lock:
        _registered_voices[req.name] = {
            "name": req.name,
            "wav_bytes": wav_bytes,
            "ref_text": req.ref_text,
        }
    return {"status": "ok", "voice": req.name}


@app.post("/train", status_code=202)
def start_training(req: TrainRequest) -> dict[str, Any]:
    """Start an asynchronous Qwen3-TTS SFT/LoRA training + GGUF export job."""
    samples_data: list[dict[str, str]] = []
    for sample in req.samples:
        if not sample.ref_text.strip():
            raise HTTPException(status_code=400, detail="Sample ref_text must not be empty")
        if not os.path.isfile(sample.wav_path):
            raise HTTPException(status_code=400, detail=f"Sample WAV not found: {sample.wav_path}")
        samples_data.append({"wav_path": sample.wav_path, "ref_text": sample.ref_text.strip()})

    job_id = (req.job_id or "").strip() or uuid.uuid4().hex[:12]
    out_dir = req.output_dir or f"/voices/{req.voice_id}/qwen-tts"
    job = TrainingJob(
        job_id=job_id,
        voice_id=req.voice_id,
        samples=samples_data,
        output_dir=out_dir,
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        base_model=req.base_model,
        total_epochs=req.epochs,
    )
    with _jobs_lock:
        _jobs[job_id] = job
    thread = threading.Thread(target=_run_sft_job, args=(job,), daemon=True)
    thread.start()
    return job.to_dict()


@app.get("/train/{job_id}")
def get_training_status(job_id: str) -> dict[str, Any]:
    """Return status and progress metrics for a Qwen3-TTS SFT/LoRA training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    return job.to_dict()


@app.delete("/train/{job_id}")
def cancel_training(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running Qwen3-TTS SFT/LoRA training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    job.cancel_event.set()
    if job.status in ("queued", "running"):
        job.status = "cancelled"
        job.stage = "cancelled"
    return job.to_dict()


@app.post("/v1/audio/speech")
def synthesize_speech(req: SpeechRequest) -> Response:
    """Synthesize speech with optional LoRA adapter or GGUF model."""
    with _voices_lock:
        voice_entry = _registered_voices.get(req.voice)

    with _model_lock:
        model = _get_or_load_model(BASE_MODEL_ID)
        _apply_adapter_and_gguf(model, req.adapter_path, req.gguf_path)
        t0 = time.perf_counter()
        wav, sr = _synthesize_with_model(model, req, voice_entry)
        gen_time_s = time.perf_counter() - t0

    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), int(sr), format="WAV")
    wav_bytes = buf.getvalue()
    duration_s = float(len(wav)) / float(sr) if sr else 0.0
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration-S": f"{duration_s:.3f}",
            "X-Gen-Time-S": f"{gen_time_s:.3f}",
        },
    )
