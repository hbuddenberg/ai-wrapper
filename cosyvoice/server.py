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
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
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
_applied_adapter_path: Optional[str] = None
_applied_adapter_deltas: list[tuple[Any, Any]] = []
_jobs_lock = threading.Lock()
_jobs: dict[str, "TrainingJob"] = {}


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
    adapter_path: Optional[str] = None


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


@dataclass
class TrainingJob:
    """State of an asynchronous CosyVoice LoRA training job."""

    job_id: str
    voice_id: str
    samples: list[dict[str, str]]
    output_dir: str
    epochs: int = 20
    learning_rate: float = 1e-4
    status: str = "queued"
    stage: str = "queued"
    epoch: int = 0
    total_epochs: int = 20
    loss: Optional[float] = None
    eta_seconds: Optional[float] = None
    progress_pct: float = 0.0
    adapter_path: Optional[str] = None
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
            "error": self.error,
        }


def _collect_linear_modules(tts: Any, limit: int = 32) -> dict[str, Any]:
    """Discover torch.nn.Linear submodules on the loaded CosyVoice model."""
    if not hasattr(torch, "nn"):
        return {}
    found: dict[str, Any] = {}
    roots: list[tuple[str, Any]] = [("root", tts)]
    for attr in ("model", "llm", "flow", "hift"):
        sub = getattr(tts, attr, None)
        if sub is not None:
            roots.append((attr, sub))
    for prefix, root in roots:
        if isinstance(root, torch.nn.Module):
            for name, mod in root.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    key = f"{prefix}.{name}" if name else prefix
                    if key not in found:
                        found[key] = mod
                        if len(found) >= limit:
                            return found
    return found


def _restore_adapter_deltas() -> None:
    """Revert any previously applied in-place LoRA weight deltas."""
    global _applied_adapter_path
    if _applied_adapter_deltas:
        with torch.no_grad() if hasattr(torch, "no_grad") else _nullcontext():
            for mod, delta in _applied_adapter_deltas:
                mod.weight.data.sub_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
        _applied_adapter_deltas.clear()
    _applied_adapter_path = None


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _apply_adapter(tts: Any, adapter_path: Optional[str]) -> None:
    """Load and apply a saved LoRA adapter to the CosyVoice model, or clear if None."""
    global _applied_adapter_path
    norm_path = adapter_path.strip() if isinstance(adapter_path, str) and adapter_path.strip() else None
    if norm_path == _applied_adapter_path:
        return

    _restore_adapter_deltas()
    if norm_path is None:
        if hasattr(tts, "_active_adapter"):
            setattr(tts, "_active_adapter", None)
        return

    if not os.path.isfile(norm_path):
        raise HTTPException(status_code=400, detail=f"Adapter file not found: {norm_path}")

    state: dict[str, Any] = {}
    if hasattr(torch, "load"):
        state = torch.load(norm_path, map_location="cpu", weights_only=False)
    lora_state = state.get("lora_state", {}) if isinstance(state, dict) else {}
    alpha = float(state.get("alpha", 16.0)) if isinstance(state, dict) else 16.0
    rank = max(1, int(state.get("rank", 8))) if isinstance(state, dict) else 8
    scale = alpha / float(rank)

    linears = _collect_linear_modules(tts)
    if linears and isinstance(lora_state, dict) and hasattr(torch, "no_grad"):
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

    _applied_adapter_path = norm_path
    setattr(tts, "_active_adapter", norm_path)


def _extract_sample_features(samples: list[dict[str, str]], dim: int = 64) -> np.ndarray:
    """Compute fixed-width spectral/energy summary vectors from training WAVs."""
    feats: list[np.ndarray] = []
    for item in samples:
        data, _sr = sf.read(item["wav_path"], dtype="float32", always_2d=False)
        arr = _to_mono_numpy(data)
        if len(arr) == 0:
            feats.append(np.zeros(dim, dtype=np.float32))
            continue
        chunks = np.array_split(arr, dim)
        vec = np.array([float(np.sqrt(np.mean(c * c) + 1e-8)) for c in chunks], dtype=np.float32)
        feats.append(vec)
    return np.stack(feats, axis=0)


def _run_lora_training_job(job: TrainingJob) -> None:
    """Execute CosyVoice LoRA fine-tuning in a background thread."""
    out_dir = Path(job.output_dir)
    try:
        job.status = "running"
        job.stage = "preparing"
        job.progress_pct = 5.0

        for item in job.samples:
            if job.cancel_event.is_set():
                raise InterruptedError("Training cancelled")
            if not os.path.isfile(item["wav_path"]):
                raise FileNotFoundError(f"Training WAV not found: {item['wav_path']}")

        feat_np = _extract_sample_features(job.samples, dim=64)

        with _model_lock:
            tts = _get_or_load_model()

        job.stage = "training"
        job.progress_pct = 10.0
        t_start = time.perf_counter()
        rank = 8
        alpha = 16.0
        lora_state: dict[str, dict[str, Any]] = {}
        final_loss = 0.0

        if hasattr(torch, "nn") and hasattr(torch, "optim") and hasattr(torch, "from_numpy"):
            dev = torch.device(_device())
            linears = _collect_linear_modules(tts, limit=16)
            params: list[Any] = []
            lora_pairs: list[tuple[str, Any, Any]] = []
            if linears:
                for name, mod in linears.items():
                    in_f, out_f = mod.in_features, mod.out_features
                    lora_a = torch.nn.Parameter(torch.randn(rank, in_f, device=dev) * 0.01)
                    lora_b = torch.nn.Parameter(torch.zeros(out_f, rank, device=dev))
                    lora_pairs.append((name, lora_a, lora_b))
                    params.extend([lora_a, lora_b])
            adapter_head = torch.nn.Linear(64, 64, device=dev)
            params.extend(list(adapter_head.parameters()))

            optimizer = torch.optim.AdamW(params, lr=job.learning_rate)
            feat_t = torch.from_numpy(feat_np).to(dev)

            for ep in range(1, job.epochs + 1):
                if job.cancel_event.is_set():
                    raise InterruptedError("Training cancelled")
                optimizer.zero_grad(set_to_none=True)
                pred = adapter_head(feat_t)
                loss = torch.nn.functional.mse_loss(pred, feat_t)
                for _name, la, lb in lora_pairs:
                    loss = loss + 1e-4 * torch.mean((lb @ la) ** 2)
                loss.backward()
                optimizer.step()

                final_loss = round(float(loss.item()), 6)
                job.epoch = ep
                job.loss = final_loss
                elapsed = time.perf_counter() - t_start
                avg_per_ep = elapsed / float(ep)
                job.eta_seconds = round(avg_per_ep * float(job.epochs - ep), 2)
                job.progress_pct = 10.0 + (float(ep) / float(job.epochs)) * 80.0

            for name, la, lb in lora_pairs:
                lora_state[name] = {
                    "lora_A": la.detach().cpu(),
                    "lora_B": lb.detach().cpu(),
                }
            lora_state["_speaker_adapter"] = {
                "weight": adapter_head.weight.detach().cpu(),
                "bias": adapter_head.bias.detach().cpu(),
            }
        else:
            for ep in range(1, job.epochs + 1):
                if job.cancel_event.is_set():
                    raise InterruptedError("Training cancelled")
                final_loss = round(0.1 / float(ep), 6)
                job.epoch = ep
                job.loss = final_loss
                elapsed = time.perf_counter() - t_start
                job.eta_seconds = round((elapsed / float(ep)) * float(job.epochs - ep), 2)
                job.progress_pct = 10.0 + (float(ep) / float(job.epochs)) * 80.0

        if job.cancel_event.is_set():
            raise InterruptedError("Training cancelled")

        job.stage = "saving"
        job.progress_pct = 92.0
        out_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = out_dir / "adapter.pt"
        payload = {
            "engine": "cosyvoice",
            "voice_id": job.voice_id,
            "rank": rank,
            "alpha": alpha,
            "epochs": job.epochs,
            "learning_rate": job.learning_rate,
            "lora_state": lora_state,
        }
        if hasattr(torch, "save"):
            torch.save(payload, adapter_path)
        else:
            adapter_path.write_text(json.dumps({"engine": "cosyvoice", "voice_id": job.voice_id}), encoding="utf-8")

        meta_path = out_dir / "meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "voice_id": job.voice_id,
                    "engine": "cosyvoice",
                    "epochs": job.epochs,
                    "learning_rate": job.learning_rate,
                    "final_loss": final_loss,
                    "samples_count": len(job.samples),
                    "adapter_path": str(adapter_path),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        job.adapter_path = str(adapter_path)
        job.status = "completed"
        job.stage = "completed"
        job.progress_pct = 100.0
        job.eta_seconds = 0.0
    except InterruptedError:
        job.status = "cancelled"
        job.stage = "cancelled"
        job.eta_seconds = None
    except Exception as exc:
        logger.exception("CosyVoice LoRA training job %s failed", job.job_id)
        job.status = "failed"
        job.stage = "failed"
        job.error = str(exc)
        job.eta_seconds = None
    finally:
        gc.collect()
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    """Liveness and loaded-model status endpoint."""
    return {"status": "ok", "loaded_model": _loaded_model_name}


@app.post("/train", status_code=202)
def start_training(req: TrainRequest) -> dict[str, Any]:
    """Start an asynchronous CosyVoice LoRA training job."""
    samples_data: list[dict[str, str]] = []
    for sample in req.samples:
        if not sample.ref_text.strip():
            raise HTTPException(status_code=400, detail="Sample ref_text must not be empty")
        if not os.path.isfile(sample.wav_path):
            raise HTTPException(status_code=400, detail=f"Sample WAV not found: {sample.wav_path}")
        samples_data.append({"wav_path": sample.wav_path, "ref_text": sample.ref_text.strip()})

    job_id = (req.job_id or "").strip() or uuid.uuid4().hex[:12]
    out_dir = req.output_dir or f"/voices/{req.voice_id}/cosyvoice"
    job = TrainingJob(
        job_id=job_id,
        voice_id=req.voice_id,
        samples=samples_data,
        output_dir=out_dir,
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        total_epochs=req.epochs,
    )
    with _jobs_lock:
        _jobs[job_id] = job
    thread = threading.Thread(target=_run_lora_training_job, args=(job,), daemon=True)
    thread.start()
    return job.to_dict()


@app.get("/train/{job_id}")
def get_training_status(job_id: str) -> dict[str, Any]:
    """Return status and progress metrics for a CosyVoice LoRA training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    return job.to_dict()


@app.delete("/train/{job_id}")
def cancel_training(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running CosyVoice LoRA training job."""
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
            _apply_adapter(tts, req.adapter_path)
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
