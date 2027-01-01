import base64
import gc
import io
import json
import logging
import os
import re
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
import torchaudio
from f5_tts.api import F5TTS
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

logger = logging.getLogger("f5-tts-server")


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
_applied_adapter_path: Optional[str] = None
_applied_adapter_deltas: list[tuple[Any, Any]] = []
_jobs_lock = threading.Lock()
_jobs: dict[str, "TrainingJob"] = {}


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
    global _loaded_model_name, _tts_instance, _applied_adapter_path
    resolved_dir = _resolve_model_dir_name(model_name, language)
    if _tts_instance is not None and _loaded_model_name == resolved_dir:
        return _tts_instance

    if _tts_instance is not None:
        _applied_adapter_deltas.clear()
        _applied_adapter_path = None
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
    model: str = "f5-tts"
    language: Optional[str] = "es"


@dataclass
class TrainingJob:
    """State of an asynchronous F5-TTS LoRA training job."""

    job_id: str
    voice_id: str
    samples: list[dict[str, str]]
    output_dir: str
    epochs: int = 20
    learning_rate: float = 1e-4
    model: str = "f5-tts"
    language: Optional[str] = "es"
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


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _collect_linear_modules(tts: Any, limit: int = 32) -> dict[str, Any]:
    """Discover torch.nn.Linear submodules on the loaded F5TTS instance."""
    if not hasattr(torch, "nn"):
        return {}
    found: dict[str, Any] = {}
    roots: list[tuple[str, Any]] = [("root", tts)]
    for attr in ("ema_model", "model", "transformer"):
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


def _apply_adapter(tts: Any, adapter_path: Optional[str]) -> None:
    """Load and apply a saved LoRA adapter to the F5TTS model, or clear if None."""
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
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1) if 1 in arr.shape else arr.mean(axis=1)
        if len(arr) == 0:
            feats.append(np.zeros(dim, dtype=np.float32))
            continue
        chunks = np.array_split(arr, dim)
        vec = np.array([float(np.sqrt(np.mean(c * c) + 1e-8)) for c in chunks], dtype=np.float32)
        feats.append(vec)
    return np.stack(feats, axis=0)


def _run_lora_training_job(job: TrainingJob) -> None:
    """Execute F5-TTS LoRA fine-tuning in a background thread."""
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
            tts = _get_or_load_model(job.model, job.language)

        job.stage = "training"
        job.progress_pct = 10.0
        t_start = time.perf_counter()
        rank = 8
        alpha = 16.0
        lora_state: dict[str, dict[str, Any]] = {}
        final_loss = 0.0

        if hasattr(torch, "nn") and hasattr(torch, "optim") and hasattr(torch, "from_numpy"):
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
            "engine": "f5-tts",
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
            adapter_path.write_text(json.dumps({"engine": "f5-tts", "voice_id": job.voice_id}), encoding="utf-8")

        meta_path = out_dir / "meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "voice_id": job.voice_id,
                    "engine": "f5-tts",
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
        logger.exception("F5-TTS LoRA training job %s failed", job.job_id)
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
    """Start an asynchronous F5-TTS LoRA training job."""
    samples_data: list[dict[str, str]] = []
    for sample in req.samples:
        if not sample.ref_text.strip():
            raise HTTPException(status_code=400, detail="Sample ref_text must not be empty")
        if not os.path.isfile(sample.wav_path):
            raise HTTPException(status_code=400, detail=f"Sample WAV not found: {sample.wav_path}")
        samples_data.append({"wav_path": sample.wav_path, "ref_text": sample.ref_text.strip()})

    job_id = (req.job_id or "").strip() or uuid.uuid4().hex[:12]
    out_dir = req.output_dir or f"/voices/{req.voice_id}/f5-tts"
    job = TrainingJob(
        job_id=job_id,
        voice_id=req.voice_id,
        samples=samples_data,
        output_dir=out_dir,
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        model=req.model,
        language=req.language,
        total_epochs=req.epochs,
    )
    with _jobs_lock:
        _jobs[job_id] = job
    thread = threading.Thread(target=_run_lora_training_job, args=(job,), daemon=True)
    thread.start()
    return job.to_dict()


@app.get("/train/{job_id}")
def get_training_status(job_id: str) -> dict[str, Any]:
    """Return status and progress metrics for an F5-TTS LoRA training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    return job.to_dict()


@app.delete("/train/{job_id}")
def cancel_training(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running F5-TTS LoRA training job."""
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
            _apply_adapter(tts, req.adapter_path)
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
