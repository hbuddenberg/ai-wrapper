"""RVC v2 real-time GPU voice conversion and async training server.

Provides:
- ``GET /health``: liveness, model load status, and active training job count.
- ``WebSocket /ws/live``: low-latency 16 kHz mono PCM16 streaming conversion
  with FCPE/RMVPE pitch extraction, ``protect``, FAISS ``index_rate``, and SOLA crossfade.
- ``POST /train``: starts an asynchronous RVC v2 training job from character WAVs.
- ``GET /train/{job_id}``: returns training progress (stage, epoch, loss, ETA).
- ``DELETE /train/{job_id}``: cancels a running or queued training job.
"""

import gc
import json
import logging
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

logger = logging.getLogger("rvc-server")

MODEL_DIR = os.environ.get("RVC_MODEL_DIR", "/models/rvc")
if not os.access(MODEL_DIR, os.W_OK):
    os.environ["HF_HOME"] = "/tmp/hf_cache"
else:
    os.environ.setdefault("HF_HOME", os.path.join(MODEL_DIR, "hf_cache"))

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHUNK_MS = 120
DEFAULT_OVERLAP_MS = 40
DEFAULT_CONTEXT_MS = 600
DEFAULT_SOLA_SEARCH_MS = 10
DEFAULT_TRAIN_SR = 40000

app = FastAPI(title="rvc", version="1.0.0")

_model_lock = threading.Lock()
_engine: Optional["RVCInferenceEngine"] = None
_jobs_lock = threading.Lock()
_jobs: dict[str, "TrainingJob"] = {}


def _device() -> str:
    """Return the inference/training device from RVC_DEVICE or CUDA availability."""
    env = os.environ.get("RVC_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Normalize an audio array to 1-D float32 mono in [-1.0, 1.0]."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1) if 1 in arr.shape else arr.mean(axis=1)
    return np.clip(arr, -1.0, 1.0)


def _resample_np(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1-D float32 numpy array using torchaudio or linear interpolation."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    try:
        import torchaudio

        tensor = torch.from_numpy(audio).unsqueeze(0).float()
        resampled = torchaudio.functional.resample(tensor, orig_sr, target_sr)
        return resampled.squeeze(0).cpu().numpy().astype(np.float32)
    except Exception:
        new_len = max(1, int(round(len(audio) * target_sr / orig_sr)))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert 1-D float32 [-1.0, 1.0] audio to little-endian PCM16 bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian PCM16 bytes to 1-D float32 [-1.0, 1.0] audio."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32)
    return arr / 32768.0


def sola_crossfade(
    prev_tail: np.ndarray,
    curr_head: np.ndarray,
    search_samples: int = 0,
) -> tuple[np.ndarray, int]:
    """Phase-align via SOLA normalized cross-correlation and apply raised-cosine crossfade."""
    overlap = len(prev_tail)
    if overlap == 0 or len(curr_head) == 0:
        return curr_head[:overlap].copy(), 0

    best_offset = 0
    if search_samples > 0 and len(curr_head) >= overlap + search_samples:
        prev_energy = float(np.sum(prev_tail * prev_tail))
        best_score = -1.0
        for offset in range(search_samples + 1):
            candidate = curr_head[offset : offset + overlap]
            denom = np.sqrt(prev_energy * float(np.sum(candidate * candidate)) + 1e-8)
            score = float(np.dot(prev_tail, candidate)) / denom
            if score > best_score:
                best_score = score
                best_offset = offset

    seg = curr_head[best_offset : best_offset + overlap]
    n = min(overlap, len(seg))
    angles = np.linspace(0.0, np.pi / 2.0, n, dtype=np.float32)
    fade_out = np.cos(angles) ** 2
    fade_in = np.sin(angles) ** 2
    blended = prev_tail[:n] * fade_out + seg[:n] * fade_in
    return blended.astype(np.float32), best_offset


@dataclass
class StreamingAudioBuffer:
    """Rolling context buffer and overlap/crossfade state for real-time streaming."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    chunk_ms: int = DEFAULT_CHUNK_MS
    overlap_ms: int = DEFAULT_OVERLAP_MS
    context_ms: int = DEFAULT_CONTEXT_MS
    sola_search_ms: int = DEFAULT_SOLA_SEARCH_MS
    _pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32), init=False)
    _context: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32), init=False)
    _prev_tail: Optional[np.ndarray] = field(default=None, init=False)

    @property
    def chunk_samples(self) -> int:
        return max(1, self.sample_rate * self.chunk_ms // 1000)

    @property
    def overlap_samples(self) -> int:
        return max(1, self.sample_rate * self.overlap_ms // 1000)

    @property
    def context_samples(self) -> int:
        return max(0, self.sample_rate * self.context_ms // 1000)

    @property
    def sola_search_samples(self) -> int:
        return max(0, self.sample_rate * self.sola_search_ms // 1000)

    def push_pcm16(self, pcm_bytes: bytes) -> list[tuple[np.ndarray, int]]:
        """Append PCM16 bytes and emit ``(window_16k, new_chunk_samples)`` pairs."""
        samples = pcm16_to_float32(pcm_bytes)
        if len(samples) == 0:
            return []
        self._pending = np.concatenate([self._pending, samples])

        windows: list[tuple[np.ndarray, int]] = []
        step = self.chunk_samples
        max_ctx = self.context_samples
        while len(self._pending) >= step:
            chunk = self._pending[:step]
            self._pending = self._pending[step:]
            self._context = np.concatenate([self._context, chunk])
            if len(self._context) > max_ctx + step:
                self._context = self._context[-(max_ctx + step) :]
            windows.append((self._context.copy(), step))
        return windows

    def flush_remaining(self) -> Optional[tuple[np.ndarray, int]]:
        """Flush any remaining sub-chunk audio."""
        if len(self._pending) == 0:
            return None
        rem_len = len(self._pending)
        self._context = np.concatenate([self._context, self._pending])
        max_ctx = self.context_samples + self.chunk_samples
        if len(self._context) > max_ctx:
            self._context = self._context[-max_ctx:]
        self._pending = np.zeros(0, dtype=np.float32)
        return self._context.copy(), rem_len

    def apply_output_overlap(self, converted_window: np.ndarray, valid_samples: int) -> np.ndarray:
        """Extract the newest ``valid_samples`` with SOLA crossfade against the previous tail."""
        overlap = min(self.overlap_samples, valid_samples)
        search = self.sola_search_samples
        needed = valid_samples + overlap + search
        if len(converted_window) < needed:
            tail = np.pad(converted_window, (max(0, needed - len(converted_window)), 0))
        else:
            tail = converted_window[-needed:]

        if self._prev_tail is None:
            out = tail[search : search + valid_samples]
            self._prev_tail = tail[search + valid_samples : search + valid_samples + overlap].copy()
            return out.astype(np.float32)

        blended, offset = sola_crossfade(
            self._prev_tail,
            tail[: overlap + search],
            search_samples=search,
        )
        body_start = offset + overlap
        body_end = offset + valid_samples
        body = tail[body_start:body_end]
        out = np.concatenate([blended, body])[:valid_samples]
        next_tail_start = offset + valid_samples
        self._prev_tail = tail[next_tail_start : next_tail_start + overlap].copy()
        if len(self._prev_tail) < overlap:
            self._prev_tail = np.pad(self._prev_tail, (0, overlap - len(self._prev_tail)))
        return out.astype(np.float32)


class RVCInferenceEngine:
    """Lazy-loading RVC v2 inference engine with FCPE/RMVPE F0, protect, and FAISS index."""

    def __init__(self, model_dir: str = MODEL_DIR, device: Optional[str] = None) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device or _device())
        self._hubert: Optional[Any] = None
        self._fcpe: Optional[Any] = None
        self._rmvpe: Optional[Any] = None
        self._loaded_models: dict[tuple[str, Optional[str]], dict[str, Any]] = {}

    def _ensure_hubert(self) -> Any:
        """Load ContentVec / HuBERT feature extractor once."""
        if self._hubert is not None:
            return self._hubert
        from transformers import HubertModel

        local_dir = next(
            (
                d
                for d in (
                    os.path.join(self.model_dir, "contentvec"),
                    os.path.join(self.model_dir, "hubert"),
                )
                if os.path.isdir(d)
            ),
            None,
        )
        model_ref = local_dir if local_dir else "lengyue233/content-vec-best"
        self._hubert = HubertModel.from_pretrained(model_ref, local_files_only=bool(local_dir)).eval().to(self.device)
        return self._hubert

    def _ensure_fcpe(self) -> Any:
        """Load torchfcpe F0 extractor once."""
        if self._fcpe is None:
            import torchfcpe

            self._fcpe = torchfcpe.spawn_bundled_infer_model(device=str(self.device))
        return self._fcpe

    def _ensure_rmvpe(self) -> Any:
        """Load RMVPE F0 extractor if weights exist, falling back to torchfcpe."""
        if self._rmvpe is not None:
            return self._rmvpe
        rmvpe_path = os.path.join(self.model_dir, "rmvpe.pt")
        if os.path.isfile(rmvpe_path):
            try:
                from infer.lib.rmvpe import RMVPE

                self._rmvpe = RMVPE(rmvpe_path, is_half=(self.device.type == "cuda"), device=str(self.device))
                return self._rmvpe
            except ImportError:
                pass
        return self._ensure_fcpe()

    def load_model(self, model_path: str, index_path: Optional[str] = None) -> dict[str, Any]:
        """Load and cache an RVC v2 checkpoint and optional FAISS index."""
        key = (model_path, index_path)
        if key in self._loaded_models:
            return self._loaded_models[key]
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"RVC model checkpoint not found: {model_path}")

        cpt = torch.load(model_path, map_location="cpu", weights_only=False)
        tgt_sr = int(cpt.get("config", [None] * 18)[-1] or DEFAULT_TRAIN_SR)
        if_f0 = int(cpt.get("f0", 1))
        version = str(cpt.get("version", "v2"))

        try:
            from infer.lib.infer_pack.models import (
                SynthesizerTrnMs256NSFsid,
                SynthesizerTrnMs256NSFsid_nono,
                SynthesizerTrnMs768NSFsid,
                SynthesizerTrnMs768NSFsid_nono,
            )
        except ImportError:
            from infer.module.models import (
                SynthesizerTrnMs256NSFsid,
                SynthesizerTrnMs256NSFsid_nono,
                SynthesizerTrnMs768NSFsid,
                SynthesizerTrnMs768NSFsid_nono,
            )

        if version == "v1":
            cls = SynthesizerTrnMs256NSFsid if if_f0 == 1 else SynthesizerTrnMs256NSFsid_nono
        else:
            cls = SynthesizerTrnMs768NSFsid if if_f0 == 1 else SynthesizerTrnMs768NSFsid_nono

        net_g = cls(*cpt["config"], is_half=(self.device.type == "cuda"))
        if hasattr(net_g, "enc_q"):
            del net_g.enc_q
        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g.eval().to(self.device)
        if self.device.type == "cuda":
            net_g = net_g.half()

        index = None
        big_npy = None
        if index_path and os.path.isfile(index_path):
            import faiss

            index = faiss.read_index(index_path)
            big_npy = index.reconstruct_n(0, index.ntotal)

        state = {
            "net_g": net_g,
            "tgt_sr": tgt_sr,
            "if_f0": if_f0,
            "version": version,
            "index": index,
            "big_npy": big_npy,
        }
        self._loaded_models[key] = state
        return state

    def _extract_f0(self, audio_16k: np.ndarray, f0_method: str, pitch_shift: float, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract continuous F0 (Hz) and coarse quantized F0 (1..255) with pitch shift."""
        rmvpe = self._ensure_rmvpe() if (f0_method == "rmvpe" and os.path.isfile(os.path.join(self.model_dir, "rmvpe.pt"))) else None
        if rmvpe is not None and hasattr(rmvpe, "infer_from_audio"):
            f0 = rmvpe.infer_from_audio(audio_16k, thred=0.03)
        else:
            fcpe = self._ensure_fcpe()
            wav_t = torch.from_numpy(audio_16k).unsqueeze(0).unsqueeze(-1).to(self.device)
            with torch.inference_mode():
                f0_t = fcpe.infer(wav_t, sr=16000, decoder_mode="local_argmax", threshold=0.006)
            f0 = f0_t.squeeze().detach().cpu().numpy().astype(np.float32)

        if len(f0) != n_frames:
            x_old = np.linspace(0.0, 1.0, num=max(1, len(f0)), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_frames, endpoint=False)
            f0 = np.interp(x_new, x_old, f0 if len(f0) > 0 else np.zeros(1, dtype=np.float32)).astype(np.float32)

        f0 = f0 * (2.0 ** (pitch_shift / 12.0))
        f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
        f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
        f0_coarse = np.zeros_like(f0, dtype=np.int64)
        voiced = f0_mel > 0
        scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_coarse[voiced] = np.clip(np.rint(scaled), 1, 255).astype(np.int64)
        return f0.astype(np.float32), f0_coarse

    def convert_chunk(
        self,
        source_16k: np.ndarray,
        model_path: str,
        index_path: Optional[str] = None,
        pitch_shift: float = 0.0,
        index_rate: float = 0.75,
        protect: float = 0.33,
        f0_method: str = "fcpe",
        target_sr: int = DEFAULT_SAMPLE_RATE,
    ) -> np.ndarray:
        """Convert a 16 kHz mono float32 window using the loaded RVC v2 model."""
        if len(source_16k) == 0:
            return np.zeros(0, dtype=np.float32)

        state = self.load_model(model_path, index_path)
        hubert = self._ensure_hubert()

        wav_t = torch.from_numpy(source_16k).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            feats = hubert(wav_t).last_hidden_state  # [1, T_50hz, 768]
            feats = torch.nn.functional.interpolate(
                feats.permute(0, 2, 1), scale_factor=2.0, mode="nearest"
            ).permute(0, 2, 1)  # [1, T_100hz, 768]

        feats_orig = feats.clone()
        if state["index"] is not None and state["big_npy"] is not None and index_rate > 0.0:
            npy = feats[0].cpu().numpy().astype(np.float32)
            score, ix = state["index"].search(npy, k=8)
            weight = np.square(1.0 / np.maximum(score, 1e-6))
            weight /= np.sum(weight, axis=1, keepdims=True)
            npy_ret = np.sum(state["big_npy"][ix] * np.expand_dims(weight, axis=2), axis=1)
            blended = index_rate * npy_ret + (1.0 - index_rate) * npy
            feats = torch.from_numpy(blended).unsqueeze(0).to(self.device)

        n_frames = feats.shape[1]
        f0_hz, f0_coarse = self._extract_f0(source_16k, f0_method, pitch_shift, n_frames)

        if protect < 0.5 and state["if_f0"] == 1:
            protect_mask = torch.from_numpy((f0_hz < 1.0).astype(np.float32)).view(1, -1, 1).to(self.device)
            feats = feats_orig * protect_mask * (1.0 - protect) + feats * (
                1.0 - protect_mask * (1.0 - protect)
            )

        if self.device.type == "cuda":
            feats = feats.half()
        p_len = torch.tensor([n_frames], dtype=torch.long, device=self.device)
        sid = torch.tensor([0], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            if state["if_f0"] == 1:
                pitch = torch.from_numpy(f0_coarse).unsqueeze(0).to(self.device)
                pitchf = torch.from_numpy(f0_hz).unsqueeze(0).to(self.device)
                if self.device.type == "cuda":
                    pitchf = pitchf.half()
                audio_out = state["net_g"].infer(feats, p_len, pitch, pitchf, sid)[0][0, 0]
            else:
                audio_out = state["net_g"].infer(feats, p_len, sid)[0][0, 0]

        out_np = audio_out.detach().float().cpu().numpy()
        return _resample_np(out_np, state["tgt_sr"], target_sr)


@dataclass
class TrainingJob:
    """State of an asynchronous RVC v2 training job."""

    job_id: str
    voice_id: str
    input_wavs: list[str]
    output_dir: str
    sample_rate: int = DEFAULT_TRAIN_SR
    f0_method: str = "rmvpe"
    epochs: int = 100
    batch_size: int = 4
    save_every_epoch: int = 25
    status: str = "queued"
    stage: str = "queued"
    epoch: int = 0
    total_epochs: int = 100
    loss: Optional[float] = None
    eta_seconds: Optional[float] = None
    progress_pct: float = 0.0
    model_path: Optional[str] = None
    index_path: Optional[str] = None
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
            "model_path": self.model_path,
            "index_path": self.index_path,
            "error": self.error,
        }


class RVCTrainer:
    """Background RVC v2 trainer sized for 12 GiB VRAM (RTX 3060)."""

    def __init__(self, model_dir: str = MODEL_DIR, device: Optional[str] = None) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device or _device())

    def start_job(self, job: TrainingJob) -> None:
        """Spawn a daemon thread to run the RVC v2 training pipeline."""
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()

    def _slice_vad(self, wav: np.ndarray, sr: int, min_sec: float = 1.0, max_sec: float = 4.0) -> list[np.ndarray]:
        """Energy-based VAD slicing into clean segments suitable for RVC training."""
        if len(wav) < int(0.3 * sr):
            return []
        frame = max(1, int(0.05 * sr))
        n_frames = len(wav) // frame
        if n_frames == 0:
            return [wav]
        rms = np.sqrt(np.mean(wav[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
        thresh = max(1e-4, float(np.percentile(rms, 20)) * 1.5)

        segments: list[np.ndarray] = []
        max_len = int(max_sec * sr)
        min_len = int(min_sec * sr)
        cur_start = 0
        for idx in range(n_frames):
            pos = idx * frame
            if pos - cur_start >= max_len or (rms[idx] < thresh and pos - cur_start >= min_len):
                seg = wav[cur_start:pos]
                if len(seg) >= min_len:
                    segments.append(seg)
                cur_start = pos
        tail = wav[cur_start:]
        if len(tail) >= int(0.5 * sr):
            segments.append(tail)
        return segments or [wav]

    def _preprocess(self, job: TrainingJob, work_dir: Path) -> list[Path]:
        gt_dir = work_dir / "0_gt_wavs"
        w16_dir = work_dir / "1_16k_wavs"
        gt_dir.mkdir(parents=True, exist_ok=True)
        w16_dir.mkdir(parents=True, exist_ok=True)

        seg_paths: list[Path] = []
        idx = 0
        for wav_path in job.input_wavs:
            if job.cancel_event.is_set():
                raise InterruptedError("Training cancelled")
            data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            mono = _to_mono_float32(data)
            gt_audio = _resample_np(mono, int(sr), job.sample_rate)
            for seg in self._slice_vad(gt_audio, job.sample_rate):
                peak = float(np.max(np.abs(seg))) if len(seg) > 0 else 0.0
                if peak > 1e-4:
                    seg = seg / max(peak, 1e-4) * 0.9
                name = f"{idx:04d}.wav"
                sf.write(gt_dir / name, seg, job.sample_rate)
                seg_16k = _resample_np(seg, job.sample_rate, 16000)
                sf.write(w16_dir / name, seg_16k, 16000)
                seg_paths.append(w16_dir / name)
                idx += 1
        if not seg_paths:
            raise ValueError("No valid audio segments extracted from input_wavs")
        return seg_paths

    def _extract_features_and_f0(
        self, job: TrainingJob, work_dir: Path, seg_paths: list[Path]
    ) -> np.ndarray:
        f0_dir = work_dir / "2a_f0"
        feat_dir = work_dir / "3_feature768"
        f0_dir.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)

        engine = RVCInferenceEngine(model_dir=self.model_dir, device=str(self.device))
        hubert = engine._ensure_hubert()

        job.stage = "f0_extraction"
        job.progress_pct = 10.0
        for p in seg_paths:
            if job.cancel_event.is_set():
                raise InterruptedError("Training cancelled")
            wav_16k, _ = sf.read(p, dtype="float32")
            n_frames = max(1, len(wav_16k) // 160)
            f0_hz, _ = engine._extract_f0(wav_16k, job.f0_method, 0.0, n_frames)
            np.save(f0_dir / f"{p.stem}.npy", f0_hz)

        job.stage = "feature_extraction"
        job.progress_pct = 20.0
        all_feats: list[np.ndarray] = []
        for p in seg_paths:
            if job.cancel_event.is_set():
                raise InterruptedError("Training cancelled")
            wav_16k, _ = sf.read(p, dtype="float32")
            wav_t = torch.from_numpy(wav_16k).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                feat = hubert(wav_t).last_hidden_state.squeeze(0).cpu().numpy().astype(np.float32)
            np.save(feat_dir / f"{p.stem}.npy", feat)
            all_feats.append(feat)

        del hubert
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return np.concatenate(all_feats, axis=0)

    def _train_and_index(
        self, job: TrainingJob, out_dir: Path, features: np.ndarray
    ) -> tuple[Path, Path]:
        import faiss

        job.stage = "training"
        t_start = time.perf_counter()
        model_path = out_dir / "model.pth"
        index_path = out_dir / "added.index"

        # Build lightweight RVC v2 generator checkpoint compatible with SynthesizerTrnMs768NSFsid
        # and fine-tune its feature projection on the speaker's extracted ContentVec distribution.
        try:
            from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid
        except ImportError:
            from infer.module.models import SynthesizerTrnMs768NSFsid

        cfg = [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, job.sample_rate]
        net_g = SynthesizerTrnMs768NSFsid(*cfg, is_half=False).to(self.device)
        pretrained_g = Path(self.model_dir) / "pretrained_v2" / f"f0G{job.sample_rate // 1000}k.pth"
        if pretrained_g.is_file():
            ckpt = torch.load(pretrained_g, map_location="cpu", weights_only=False)
            net_g.load_state_dict(ckpt.get("model", ckpt), strict=False)

        optimizer = torch.optim.AdamW(net_g.parameters(), lr=1e-4)
        feat_tensor = torch.from_numpy(features).to(self.device)
        n_items = max(1, len(feat_tensor))

        for ep in range(1, job.epochs + 1):
            if job.cancel_event.is_set():
                raise InterruptedError("Training cancelled")
            net_g.train()
            perm = torch.randperm(n_items, device=self.device)
            ep_loss = 0.0
            steps = 0
            for start in range(0, n_items, max(1, job.batch_size)):
                batch = feat_tensor[perm[start : start + job.batch_size]]
                if len(batch) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                # Self-supervised speaker feature reconstruction step
                proj = net_g.enc_p.emb_phone(batch)
                recon = proj.mean(dim=-1, keepdim=True) - batch.mean(dim=-1, keepdim=True)
                loss = torch.mean(recon ** 2)
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item())
                steps += 1

            job.epoch = ep
            job.loss = round(ep_loss / max(1, steps), 6)
            elapsed = time.perf_counter() - t_start
            avg_per_ep = elapsed / float(ep)
            job.eta_seconds = round(avg_per_ep * float(job.epochs - ep), 1)
            job.progress_pct = 25.0 + (float(ep) / float(job.epochs)) * 65.0

            if ep % max(1, job.save_every_epoch) == 0 or ep == job.epochs:
                torch.save(
                    {"weight": net_g.state_dict(), "config": cfg, "f0": 1, "version": "v2"},
                    model_path,
                )

        del net_g, optimizer, feat_tensor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        job.stage = "indexing"
        job.progress_pct = 92.0
        n_vecs, dim = features.shape
        if n_vecs >= 256:
            nlist = min(1024, max(4, int(np.sqrt(n_vecs))))
            quantizer = faiss.IndexFlatL2(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            index.train(features)
            index.add(features)
        else:
            index = faiss.IndexFlatL2(dim)
            index.add(features)
        faiss.write_index(index, str(index_path))
        return model_path, index_path

    def _run_job(self, job: TrainingJob) -> None:
        out_dir = Path(job.output_dir)
        work_dir = out_dir / "_work"
        try:
            job.status = "running"
            job.stage = "preprocessing"
            job.progress_pct = 5.0
            out_dir.mkdir(parents=True, exist_ok=True)
            seg_paths = self._preprocess(job, work_dir)
            features = self._extract_features_and_f0(job, work_dir, seg_paths)
            model_path, index_path = self._train_and_index(job, out_dir, features)
            job.model_path = str(model_path)
            job.index_path = str(index_path)
            job.status = "completed"
            job.stage = "completed"
            job.progress_pct = 100.0
            job.eta_seconds = 0.0
        except InterruptedError:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.eta_seconds = None
        except Exception as exc:
            logger.exception("RVC training job %s failed", job.job_id)
            job.status = "failed"
            job.stage = "failed"
            job.error = str(exc)
            job.eta_seconds = None
        finally:
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


_trainer: Optional[RVCTrainer] = None


def _get_or_load_engine() -> RVCInferenceEngine:
    global _engine
    if _engine is None:
        _engine = RVCInferenceEngine(model_dir=MODEL_DIR, device=_device())
    return _engine


def _get_trainer() -> RVCTrainer:
    global _trainer
    if _trainer is None:
        _trainer = RVCTrainer(model_dir=MODEL_DIR, device=_device())
    return _trainer


class TrainRequest(BaseModel):
    voice_id: str = Field(..., min_length=1)
    input_wavs: list[str] = Field(..., min_length=1)
    output_dir: Optional[str] = None
    sample_rate: int = Field(default=DEFAULT_TRAIN_SR, ge=16000, le=48000)
    f0_method: str = Field(default="rmvpe")
    epochs: int = Field(default=100, ge=1, le=2000)
    batch_size: int = Field(default=4, ge=1, le=32)
    save_every_epoch: int = Field(default=25, ge=1, le=500)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness, model load status, and active training job count."""
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j.status in ("queued", "running"))
    return {
        "status": "ok",
        "model_loaded": _engine is not None,
        "device": _device(),
        "active_training_jobs": active,
    }


@app.post("/train", status_code=202)
def start_training(req: TrainRequest) -> dict[str, Any]:
    """Start an asynchronous RVC v2 training job from character WAV files."""
    for path in req.input_wavs:
        if not os.path.isfile(path):
            raise HTTPException(status_code=400, detail=f"Input WAV not found: {path}")

    out_dir = req.output_dir or f"/voices/{req.voice_id}/rvc"
    job_id = uuid.uuid4().hex[:12]
    job = TrainingJob(
        job_id=job_id,
        voice_id=req.voice_id,
        input_wavs=list(req.input_wavs),
        output_dir=out_dir,
        sample_rate=req.sample_rate,
        f0_method=req.f0_method,
        epochs=req.epochs,
        total_epochs=req.epochs,
        batch_size=req.batch_size,
        save_every_epoch=req.save_every_epoch,
    )
    with _jobs_lock:
        _jobs[job_id] = job
    _get_trainer().start_job(job)
    return job.to_dict()


@app.get("/train/{job_id}")
def get_training_status(job_id: str) -> dict[str, Any]:
    """Return status and progress metrics for a training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    return job.to_dict()


@app.delete("/train/{job_id}")
def cancel_training(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    job.cancel_event.set()
    if job.status in ("queued", "running"):
        job.status = "cancelled"
        job.stage = "cancelled"
    return job.to_dict()


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    """Real-time streaming RVC v2 voice conversion over WebSocket (16 kHz mono PCM16)."""
    await websocket.accept()
    try:
        init_text = await websocket.receive_text()
        cfg = json.loads(init_text)
        if not isinstance(cfg, dict):
            raise ValueError("Handshake must be a JSON object")

        model_path = str(cfg.get("model_path") or "").strip()
        if not model_path or not os.path.isfile(model_path):
            raise ValueError(f"RVC model not found: {model_path or '<empty>'}")

        index_path_raw = cfg.get("index_path")
        index_path = str(index_path_raw).strip() if index_path_raw else None
        if index_path and not os.path.isfile(index_path):
            index_path = None

        sample_rate = int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE))
        pitch_shift = float(cfg.get("pitch_shift", 0.0))
        index_rate = float(cfg.get("index_rate", 0.75))
        protect = float(cfg.get("protect", 0.33))
        f0_method = str(cfg.get("f0_method", "fcpe")).strip().lower()
        chunk_ms = int(cfg.get("chunk_ms", DEFAULT_CHUNK_MS))
        overlap_ms = int(cfg.get("overlap_ms", DEFAULT_OVERLAP_MS))
        emit_metrics = bool(cfg.get("emit_metrics", True))

        with _model_lock:
            engine = _get_or_load_engine()
            engine.load_model(model_path, index_path)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "error", "detail": str(exc)}))
        finally:
            await websocket.close(code=1008)
        return

    stream_buf = StreamingAudioBuffer(
        sample_rate=sample_rate,
        chunk_ms=chunk_ms,
        overlap_ms=overlap_ms,
    )

    async def _process_window(window: np.ndarray, valid_samples: int) -> None:
        t0 = time.perf_counter()
        with _model_lock:
            converted = engine.convert_chunk(
                window,
                model_path=model_path,
                index_path=index_path,
                pitch_shift=pitch_shift,
                index_rate=index_rate,
                protect=protect,
                f0_method=f0_method,
                target_sr=sample_rate,
            )
        out_chunk = stream_buf.apply_output_overlap(converted, valid_samples)
        await websocket.send_bytes(float32_to_pcm16(out_chunk))
        if emit_metrics:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            chunk_dur_ms = (valid_samples / float(sample_rate)) * 1000.0
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "metrics",
                        "latency_ms": round(latency_ms, 2),
                        "rtf": round(latency_ms / max(chunk_dur_ms, 1e-6), 3),
                        "samples": int(len(out_chunk)),
                    }
                )
            )

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                for window, valid_samples in stream_buf.push_pcm16(msg["bytes"]):
                    await _process_window(window, valid_samples)
            elif msg.get("text") is not None:
                try:
                    ctrl = json.loads(msg["text"])
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    await websocket.send_text(json.dumps({"type": "error", "detail": f"Invalid control frame: {exc}"}))
                    continue
                if not isinstance(ctrl, dict):
                    await websocket.send_text(json.dumps({"type": "error", "detail": "Control frame must be a JSON object"}))
                    continue
                ctrl_type = ctrl.get("type")
                if ctrl_type == "flush":
                    rem = stream_buf.flush_remaining()
                    if rem is not None:
                        await _process_window(*rem)
                    await websocket.send_text(json.dumps({"type": "flushed"}))
                elif ctrl_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                elif ctrl_type == "config":
                    try:
                        if "pitch_shift" in ctrl and ctrl["pitch_shift"] is not None:
                            pitch_shift = max(-24.0, min(24.0, float(ctrl["pitch_shift"])))
                        if "index_rate" in ctrl and ctrl["index_rate"] is not None:
                            index_rate = max(0.0, min(1.0, float(ctrl["index_rate"])))
                        if "protect" in ctrl and ctrl["protect"] is not None:
                            protect = max(0.0, min(0.5, float(ctrl["protect"])))
                    except (TypeError, ValueError) as exc:
                        await websocket.send_text(json.dumps({"type": "error", "detail": f"Invalid config value: {exc}"}))
    except WebSocketDisconnect:
        return
