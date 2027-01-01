"""Seed-VC real-time GPU voice conversion server.

Provides:
- ``GET /health``: liveness and model load status.
- ``POST /convert``: batch voice conversion via multipart upload or JSON.
- ``WebSocket /ws/live``: low-latency 16 kHz mono PCM16 streaming conversion
  with rolling context buffer, SOLA/cosine overlap crossfade, and F0/FCPE conditioning.
"""

import base64
import binascii
import gc
import io
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

logger = logging.getLogger("seedvc-server")

MODEL_DIR = os.environ.get("SEEDVC_MODEL_DIR", "/models/seed-vc")
if not os.access(MODEL_DIR, os.W_OK):
    os.environ["HF_HOME"] = "/tmp/hf_cache"
else:
    os.environ.setdefault("HF_HOME", os.path.join(MODEL_DIR, "hf_cache"))

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHUNK_MS = 250
DEFAULT_OVERLAP_MS = 100
DEFAULT_CONTEXT_MS = 1000
DEFAULT_SOLA_SEARCH_MS = 10

F0_CKPT_REPO = "Plachta/Seed-VC"
F0_CKPT_FILE = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth"
F0_CFG_FILE = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"

BASE_CKPT_FILE = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"
BASE_CFG_FILE = "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"

CAMPPLUS_REPO = "funasr/campplus"
CAMPPLUS_FILE = "campplus_cn_common.bin"

app = FastAPI(title="seed-vc", version="1.0.0")

_model_lock = threading.Lock()
_engine: Optional["SeedVCEngine"] = None


def _device() -> str:
    """Return the inference device from SEEDVC_DEVICE or CUDA availability."""
    env = os.environ.get("SEEDVC_DEVICE", "").strip()
    if env:
        return env
    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Normalize an audio array to 1-D float32 mono."""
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


def _decode_audio_bytes(raw_bytes: bytes, target_sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Decode WAV/audio bytes into 1-D float32 mono audio at target_sr."""
    if not raw_bytes:
        raise ValueError("Empty audio payload")
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    mono = _to_mono_float32(data)
    return _resample_np(mono, int(sr), target_sr)


def _decode_b64_payload(b64_str: str, label: str) -> bytes:
    """Decode a strict base64 string into raw bytes."""
    try:
        raw = base64.b64decode(b64_str, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 {label}") from exc
    if not raw:
        raise HTTPException(status_code=400, detail=f"Empty {label} payload")
    return raw


def _encode_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Encode a 1-D float32 audio array to WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, _to_mono_float32(audio), sr, format="WAV")
    return buf.getvalue()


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
    """Phase-align via SOLA normalized cross-correlation and apply raised-cosine crossfade.

    Returns ``(blended_overlap, best_offset)`` where ``blended_overlap`` has length
    ``len(prev_tail)``.
    """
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
        """Flush any remaining sub-chunk audio padded to a valid frame."""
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


class SeedVCEngine:
    """Lazy-loading Seed-VC inference engine with F0 + torchfcpe support."""

    def __init__(self, model_dir: str = MODEL_DIR, device: Optional[str] = None) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device or _device())
        self._slots: dict[str, dict[str, Any]] = {}
        self._campplus: Optional[Any] = None
        self._fcpe: Optional[Any] = None

    def _resolve_file(self, repo_id: str, filename: str) -> str:
        """Return local file path in model_dir if present, else download into model_dir cache."""
        direct = os.path.join(self.model_dir, filename)
        if os.path.isfile(direct):
            return direct
        from huggingface_hub import hf_hub_download

        cache_dir = os.path.join(self.model_dir, "checkpoints")
        os.makedirs(cache_dir, exist_ok=True)
        return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)

    def _ensure_shared_modules(self) -> None:
        """Load CAMPPlus speaker encoder and torchfcpe F0 extractor once."""
        if self._campplus is None:
            from modules.campplus.DTDNN import CAMPPlus

            ckpt = self._resolve_file(CAMPPLUS_REPO, CAMPPLUS_FILE)
            campplus = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus.load_state_dict(torch.load(ckpt, map_location="cpu"))
            self._campplus = campplus.eval().to(self.device)

        if self._fcpe is None:
            import torchfcpe

            self._fcpe = torchfcpe.spawn_bundled_infer_model(device=str(self.device))

    def _ensure_slot(self, f0_condition: bool) -> dict[str, Any]:
        """Lazy-load either the F0-conditioned (44k) or base (22k) DiT + vocoder + whisper."""
        key = "f0" if f0_condition else "base"
        if key in self._slots:
            return self._slots[key]

        self._ensure_shared_modules()

        import yaml
        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from transformers import AutoFeatureExtractor, WhisperModel

        ckpt_file = F0_CKPT_FILE if f0_condition else BASE_CKPT_FILE
        cfg_file = F0_CFG_FILE if f0_condition else BASE_CFG_FILE
        ckpt_path = self._resolve_file(F0_CKPT_REPO, ckpt_file)
        cfg_path = self._resolve_file(F0_CKPT_REPO, cfg_file)

        with open(cfg_path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        model_params = recursive_munch(config["model_params"])
        dit_model = build_model(model_params, stage="DiT")
        dit_model, _, _, _ = load_checkpoint(
            dit_model, None, ckpt_path, load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for mod_key in dit_model:
            dit_model[mod_key].eval().to(self.device)
        dit_model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        spect = config["preprocess_params"]["spect_params"]
        sr = int(config["preprocess_params"]["sr"])
        hop_length = int(spect["hop_length"])
        mel_fn_args = {
            "n_fft": spect["n_fft"],
            "win_size": spect["win_length"],
            "hop_size": hop_length,
            "num_mels": spect["n_mels"],
            "sampling_rate": sr,
            "fmin": 0,
            "fmax": None,
            "center": False,
        }
        to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

        vocoder_name = getattr(getattr(model_params, "vocoder", None), "name", None) or (
            "nvidia/bigvgan_v2_44khz_128band_512x" if f0_condition else "nvidia/bigvgan_v2_22khz_80band_256x"
        )
        vocoder = bigvgan.BigVGAN.from_pretrained(vocoder_name, use_cuda_kernel=False)
        vocoder.remove_weight_norm()
        vocoder = vocoder.eval().to(self.device)

        whisper_name = (
            getattr(getattr(model_params, "speech_tokenizer", None), "name", None)
            or getattr(getattr(model_params, "speech_tokenizer", None), "whisper_name", None)
            or ("openai/whisper-base" if f0_condition else "openai/whisper-small")
        )
        whisper_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=whisper_dtype).to(self.device)
        del whisper_model.decoder
        whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_name)

        slot = {
            "model": dit_model,
            "to_mel": to_mel,
            "vocoder": vocoder,
            "whisper_model": whisper_model,
            "whisper_fe": whisper_fe,
            "sr": sr,
            "hop_length": hop_length,
        }
        self._slots[key] = slot
        return slot

    @torch.inference_mode()
    def _extract_whisper(self, slot: dict[str, Any], audio_16k: torch.Tensor) -> torch.Tensor:
        """Extract Whisper encoder semantic features from (1, T) 16 kHz audio."""
        fe = slot["whisper_fe"]
        wm = slot["whisper_model"]
        inputs = fe(
            [audio_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
            sampling_rate=DEFAULT_SAMPLE_RATE,
        )
        feats = wm._mask_input_features(inputs.input_features, attention_mask=inputs.attention_mask).to(self.device)
        outputs = wm.encoder(
            feats.to(wm.encoder.dtype),
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state.to(torch.float32)
        return hidden[:, : audio_16k.size(-1) // 320 + 1]

    @torch.inference_mode()
    def _extract_fcpe_f0(self, audio_16k: torch.Tensor) -> torch.Tensor:
        """Extract F0 contour (1, n_frames) from (1, T) 16 kHz audio using torchfcpe."""
        f0 = self._fcpe.infer(
            audio_16k.unsqueeze(-1).float(),
            sr=DEFAULT_SAMPLE_RATE,
            decoder_mode="local_argmax",
            threshold=0.006,
        )
        if f0.ndim == 3:
            f0 = f0.squeeze(-1)
        return f0.to(self.device)

    @torch.inference_mode()
    def prepare_reference(self, ref_16k: np.ndarray, f0_condition: bool = True) -> dict[str, Any]:
        """Precompute reference conditioning tensors for reuse across chunks."""
        slot = self._ensure_slot(f0_condition)
        sr = slot["sr"]
        max_ref = ref_16k[: DEFAULT_SAMPLE_RATE * 25]
        ref_t_16k = torch.from_numpy(max_ref).unsqueeze(0).float().to(self.device)

        import torchaudio

        ref_t_sr = torchaudio.functional.resample(ref_t_16k, DEFAULT_SAMPLE_RATE, sr)
        s_ori = self._extract_whisper(slot, ref_t_16k)
        mel2 = slot["to_mel"](ref_t_sr)
        target2_len = torch.LongTensor([mel2.size(2)]).to(self.device)

        feat2 = torchaudio.compliance.kaldi.fbank(
            ref_t_16k, num_mel_bins=80, dither=0, sample_frequency=DEFAULT_SAMPLE_RATE
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self._campplus(feat2.unsqueeze(0))

        f0_ori = self._extract_fcpe_f0(ref_t_16k) if f0_condition else None
        prompt_cond = slot["model"].length_regulator(
            s_ori, ylens=target2_len, n_quantizers=3, f0=f0_ori
        )[0]

        return {
            "f0_condition": f0_condition,
            "mel2": mel2,
            "style2": style2,
            "f0_ori": f0_ori,
            "prompt_condition": prompt_cond,
        }

    @torch.inference_mode()
    def convert_chunk(
        self,
        source_16k: np.ndarray,
        ref_state: dict[str, Any],
        f0_condition: bool = True,
        pitch_shift: float = 0.0,
        diffusion_steps: int = 10,
        inference_cfg_rate: float = 0.7,
        auto_f0_adjust: bool = True,
        target_sr: int = DEFAULT_SAMPLE_RATE,
    ) -> np.ndarray:
        """Convert a 16 kHz mono float32 source chunk using cached reference conditioning."""
        slot = self._ensure_slot(f0_condition)
        sr = slot["sr"]
        hop_length = slot["hop_length"]

        src_t_16k = torch.from_numpy(source_16k).unsqueeze(0).float().to(self.device)
        s_alt = self._extract_whisper(slot, src_t_16k)
        target_frames = max(1, int(round(len(source_16k) / DEFAULT_SAMPLE_RATE * sr / hop_length)))
        target_lengths = torch.LongTensor([target_frames]).to(self.device)

        shifted_f0 = None
        if f0_condition:
            f0_alt = self._extract_fcpe_f0(src_t_16k)
            shifted_f0 = f0_alt.clone()
            f0_ori = ref_state.get("f0_ori")
            if auto_f0_adjust and f0_ori is not None:
                voiced_ori = f0_ori[f0_ori > 1.0]
                voiced_alt = f0_alt[f0_alt > 1.0]
                if voiced_ori.numel() > 0 and voiced_alt.numel() > 0:
                    med_ori = torch.median(torch.log(voiced_ori + 1e-5))
                    med_alt = torch.median(torch.log(voiced_alt + 1e-5))
                    shifted_f0[f0_alt > 1.0] = torch.exp(torch.log(voiced_alt + 1e-5) - med_alt + med_ori)
            if pitch_shift != 0.0:
                factor = 2.0 ** (float(pitch_shift) / 12.0)
                shifted_f0[f0_alt > 1.0] = shifted_f0[f0_alt > 1.0] * factor

        cond = slot["model"].length_regulator(
            s_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0
        )[0]
        cat_cond = torch.cat([ref_state["prompt_condition"], cond], dim=1)
        mel2 = ref_state["mel2"]

        amp_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.device.type == "cuda"):
            vc_target = slot["model"].cfm.inference(
                cat_cond,
                torch.LongTensor([cat_cond.size(1)]).to(self.device),
                mel2,
                ref_state["style2"],
                None,
                int(diffusion_steps),
                inference_cfg_rate=float(inference_cfg_rate),
            )
            vc_target = vc_target[:, :, mel2.size(-1) :]

        vc_wave = slot["vocoder"](vc_target.float())[0]
        out_np = vc_wave.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return _resample_np(out_np, sr, target_sr)

    def convert_full(
        self,
        source_bytes: bytes,
        ref_bytes: bytes,
        f0_condition: bool = True,
        pitch_shift: float = 0.0,
        diffusion_steps: int = 10,
        inference_cfg_rate: float = 0.7,
        auto_f0_adjust: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Batch conversion for full WAV payloads, returning ``(audio_float32, sample_rate)``."""
        src_16k = _decode_audio_bytes(source_bytes, DEFAULT_SAMPLE_RATE)
        ref_16k = _decode_audio_bytes(ref_bytes, DEFAULT_SAMPLE_RATE)
        ref_state = self.prepare_reference(ref_16k, f0_condition=f0_condition)
        out_sr = self._ensure_slot(f0_condition)["sr"]
        out_audio = self.convert_chunk(
            src_16k,
            ref_state=ref_state,
            f0_condition=f0_condition,
            pitch_shift=pitch_shift,
            diffusion_steps=diffusion_steps,
            inference_cfg_rate=inference_cfg_rate,
            auto_f0_adjust=auto_f0_adjust,
            target_sr=out_sr,
        )
        return out_audio, out_sr


def _get_or_load_engine() -> SeedVCEngine:
    """Return the cached SeedVCEngine instance, creating it on first use."""
    global _engine
    if _engine is not None:
        return _engine
    if not os.path.isdir(MODEL_DIR):
        raise HTTPException(status_code=503, detail=f"Seed-VC model directory not found: {MODEL_DIR}")
    try:
        _engine = SeedVCEngine(model_dir=MODEL_DIR, device=_device())
    except Exception:
        logger.exception("seed-vc engine init failed")
        _engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=503, detail="Seed-VC engine failed to initialize") from None
    return _engine


class ConvertJsonRequest(BaseModel):
    source_wav: Optional[str] = None
    source_wav_b64: Optional[str] = None
    ref_wav: Optional[str] = None
    ref_wav_b64: Optional[str] = None
    f0_condition: bool = True
    pitch_shift: float = Field(default=0.0, ge=-24.0, le=24.0)
    diffusion_steps: int = Field(default=10, ge=1, le=100)
    inference_cfg_rate: float = Field(default=0.7, ge=0.0, le=2.0)
    auto_f0_adjust: bool = True


def _parse_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _parse_multipart_fallback(content_type: str, body: bytes) -> dict[str, Any]:
    """Parse multipart/form-data via stdlib email.parser when python-multipart is absent."""
    from email.parser import BytesParser
    from email.policy import default

    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = BytesParser(policy=default).parsebytes(raw_msg)
    fields: dict[str, Any] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        fields[name] = payload if part.get_filename() else payload.decode("utf-8", errors="replace")
    return fields


async def _extract_convert_inputs(request: Request) -> tuple[bytes, bytes, dict[str, Any]]:
    """Parse either JSON or multipart/form-data payload for ``POST /convert``."""
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        try:
            form = await request.form()
            src_file = form.get("source_wav")
            ref_file = form.get("ref_wav")
            src_bytes = await src_file.read() if hasattr(src_file, "read") else (bytes(src_file) if src_file else b"")
            ref_bytes = await ref_file.read() if hasattr(ref_file, "read") else (bytes(ref_file) if ref_file else b"")
            fields = form
        except AssertionError:
            fields = _parse_multipart_fallback(content_type, await request.body())
            src_bytes = fields.get("source_wav", b"")
            ref_bytes = fields.get("ref_wav", b"")
        if not src_bytes or not ref_bytes:
            raise HTTPException(status_code=400, detail="Both source_wav and ref_wav files are required")
        params = {
            "f0_condition": _parse_bool(fields.get("f0_condition", True), True),
            "pitch_shift": float(fields.get("pitch_shift", 0.0)),
            "diffusion_steps": int(fields.get("diffusion_steps", 10)),
            "inference_cfg_rate": float(fields.get("inference_cfg_rate", 0.7)),
            "auto_f0_adjust": _parse_bool(fields.get("auto_f0_adjust", True), True),
        }
        return src_bytes, ref_bytes, params

    try:
        body = await request.json()
        req = ConvertJsonRequest(**body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    src_b64 = req.source_wav_b64 or req.source_wav
    ref_b64 = req.ref_wav_b64 or req.ref_wav
    if not src_b64 or not ref_b64:
        raise HTTPException(status_code=400, detail="Both source_wav and ref_wav are required")

    src_bytes = _decode_b64_payload(src_b64, "source_wav")
    ref_bytes = _decode_b64_payload(ref_b64, "ref_wav")
    params = {
        "f0_condition": req.f0_condition,
        "pitch_shift": req.pitch_shift,
        "diffusion_steps": req.diffusion_steps,
        "inference_cfg_rate": req.inference_cfg_rate,
        "auto_f0_adjust": req.auto_f0_adjust,
    }
    return src_bytes, ref_bytes, params


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and model-loaded status endpoint."""
    return {"status": "ok", "model_loaded": _engine is not None, "device": _device()}


@app.post("/convert")
async def convert_audio(request: Request) -> Response:
    """Batch voice conversion endpoint accepting multipart or JSON payloads."""
    src_bytes, ref_bytes, params = await _extract_convert_inputs(request)

    with _model_lock:
        engine = _get_or_load_engine()
        t0 = time.perf_counter()
        try:
            audio, sr = engine.convert_full(src_bytes, ref_bytes, **params)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            logger.exception("seed-vc batch conversion failed")
            raise HTTPException(status_code=500, detail="Voice conversion failed") from None
        gen_time_s = time.perf_counter() - t0

    wav_bytes = _encode_wav_bytes(audio, sr)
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


def _load_ws_reference(cfg: dict[str, Any], target_sr: int) -> np.ndarray:
    """Load and decode reference audio from ``ref_audio_b64`` or ``ref_path``."""
    if cfg.get("ref_audio_b64"):
        raw = _decode_b64_payload(str(cfg["ref_audio_b64"]), "ref_audio_b64")
        return _decode_audio_bytes(raw, target_sr)
    if cfg.get("ref_path"):
        ref_path = str(cfg["ref_path"])
        if not os.path.isfile(ref_path):
            raise ValueError(f"Reference file not found: {ref_path}")
        with open(ref_path, "rb") as fh:
            return _decode_audio_bytes(fh.read(), target_sr)
    raise ValueError("Missing ref_audio_b64 or ref_path in handshake")


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    """Real-time streaming voice conversion over WebSocket (16 kHz mono PCM16)."""
    await websocket.accept()
    try:
        init_text = await websocket.receive_text()
        cfg = json.loads(init_text)
        if not isinstance(cfg, dict):
            raise ValueError("Handshake must be a JSON object")

        sample_rate = int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE))
        f0_condition = bool(cfg.get("f0_condition", True))
        pitch_shift = float(cfg.get("pitch_shift", 0.0))
        diffusion_steps = int(cfg.get("diffusion_steps", 10))
        inference_cfg_rate = float(cfg.get("inference_cfg_rate", 0.7))
        auto_f0_adjust = bool(cfg.get("auto_f0_adjust", True))
        chunk_ms = int(cfg.get("chunk_ms", DEFAULT_CHUNK_MS))
        overlap_ms = int(cfg.get("overlap_ms", DEFAULT_OVERLAP_MS))
        emit_metrics = bool(cfg.get("emit_metrics", True))

        ref_audio = _load_ws_reference(cfg, DEFAULT_SAMPLE_RATE)
        with _model_lock:
            engine = _get_or_load_engine()
            ref_state = engine.prepare_reference(ref_audio, f0_condition=f0_condition)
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
                ref_state=ref_state,
                f0_condition=f0_condition,
                pitch_shift=pitch_shift,
                diffusion_steps=diffusion_steps,
                inference_cfg_rate=inference_cfg_rate,
                auto_f0_adjust=auto_f0_adjust,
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
                        if "diffusion_steps" in ctrl and ctrl["diffusion_steps"] is not None:
                            diffusion_steps = max(1, min(100, int(ctrl["diffusion_steps"])))
                        if "inference_cfg_rate" in ctrl and ctrl["inference_cfg_rate"] is not None:
                            inference_cfg_rate = max(0.0, min(2.0, float(ctrl["inference_cfg_rate"])))
                    except (TypeError, ValueError) as exc:
                        await websocket.send_text(json.dumps({"type": "error", "detail": f"Invalid config value: {exc}"}))
    except WebSocketDisconnect:
        return
