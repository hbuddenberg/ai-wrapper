import base64
import io
import math
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from faster_whisper import WhisperModel
from pydantic import BaseModel
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.signal import resample_poly

TARGET_SR = 16000
YOUTUBE_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
)

app = FastAPI(title="audio-analyzer", version="1.0.0")

_whisper_lock = threading.Lock()
_whisper_model: Optional[WhisperModel] = None

_encoder_lock = threading.Lock()
_voice_encoder: Optional[VoiceEncoder] = None


WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "small")


def get_whisper_model() -> WhisperModel:
    """Return a cached CPU int8 faster-whisper model (WHISPER_MODEL, default small)."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
    return _whisper_model


def get_voice_encoder() -> VoiceEncoder:
    """Return a cached CPU Resemblyzer VoiceEncoder."""
    global _voice_encoder
    if _voice_encoder is None:
        with _encoder_lock:
            if _voice_encoder is None:
                _voice_encoder = VoiceEncoder(device="cpu")
    return _voice_encoder


def decode_audio_16k_mono(wav_b64: str) -> tuple[np.ndarray, float]:
    """Decode base64 audio bytes into 16kHz mono float32 samples and duration in seconds."""
    try:
        raw_bytes = base64.b64decode(wav_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != TARGET_SR:
            gcd = math.gcd(sr, TARGET_SR)
            mono = resample_poly(mono, TARGET_SR // gcd, sr // gcd).astype(np.float32)
    except Exception:
        mono = _decode_with_ffmpeg(raw_bytes)

    if mono.size == 0:
        raise HTTPException(status_code=400, detail="Decoded audio has zero samples")

    duration_s = float(mono.size) / float(TARGET_SR)
    return mono, duration_s


def _decode_with_ffmpeg(raw_bytes: bytes) -> np.ndarray:
    """Fallback decoder using ffmpeg to convert arbitrary audio to 16kHz mono float32."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "pipe:1",
        ],
        input=raw_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {err_msg}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def estimate_f0_stats(
    samples: np.ndarray,
    sr: int = TARGET_SR,
    fmin: float = 65.0,
    fmax: float = 500.0,
) -> tuple[float, float]:
    """Estimate F0 median (Hz) and standard deviation (semitones) using YIN."""
    frame_len = 1024
    hop_len = 256
    if samples.size < frame_len:
        return 0.0, 0.0

    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_len // 2, int(sr / fmin))
    if tau_max <= tau_min:
        return 0.0, 0.0

    rms_threshold = 0.01 * float(np.max(np.abs(samples)) + 1e-8)
    yin_threshold = 0.15
    f0_values: list[float] = []

    for start in range(0, samples.size - frame_len + 1, hop_len):
        frame = samples[start : start + frame_len]
        if float(np.sqrt(np.mean(frame * frame))) < rms_threshold:
            continue

        # Squared difference function for lags [0, tau_max]
        diff = np.zeros(tau_max + 1, dtype=np.float64)
        for tau in range(1, tau_max + 1):
            delta = frame[:-tau] - frame[tau:]
            diff[tau] = float(np.dot(delta, delta))

        # Cumulative mean normalized difference function
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running_sum = 0.0
        for tau in range(1, tau_max + 1):
            running_sum += diff[tau]
            if running_sum > 0.0:
                cmndf[tau] = diff[tau] * tau / running_sum

        segment = cmndf[tau_min : tau_max + 1]
        below = np.where(segment < yin_threshold)[0]
        if below.size > 0:
            tau_rel = int(below[0])
            while tau_rel + 1 < segment.size and segment[tau_rel + 1] < segment[tau_rel]:
                tau_rel += 1
            best_tau = tau_min + tau_rel
            f0_values.append(float(sr) / float(best_tau))

    if not f0_values:
        return 0.0, 0.0

    f0_arr = np.asarray(f0_values, dtype=np.float64)
    median_hz = float(np.median(f0_arr))
    if median_hz <= 0.0:
        return 0.0, 0.0

    semitones = 12.0 * np.log2(f0_arr / median_hz)
    std_semitones = float(np.std(semitones))
    return round(median_hz, 2), round(std_semitones, 2)


def compute_speaker_similarity(ref_samples: np.ndarray, gen_samples: np.ndarray) -> float:
    """Compute cosine similarity in [0.0, 1.0] between Resemblyzer speaker embeddings."""
    encoder = get_voice_encoder()
    ref_wav = preprocess_wav(ref_samples, source_sr=TARGET_SR)
    gen_wav = preprocess_wav(gen_samples, source_sr=TARGET_SR)
    if ref_wav.size == 0 or gen_wav.size == 0:
        return 0.0

    ref_emb = encoder.embed_utterance(ref_wav)
    gen_emb = encoder.embed_utterance(gen_wav)
    denom = float(np.linalg.norm(ref_emb) * np.linalg.norm(gen_emb))
    if denom <= 1e-12:
        return 0.0

    cosine = float(np.dot(ref_emb, gen_emb) / denom)
    return round(max(0.0, min(1.0, cosine)), 4)


def run_transcription(samples: np.ndarray, language: Optional[str]) -> tuple[str, str]:
    """Transcribe 16kHz mono float32 audio with faster-whisper."""
    model = get_whisper_model()
    segments, info = model.transcribe(samples, language=language)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    return text, info.language


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute word error rate using normalized word-level Levenshtein distance."""
    ref_words = _normalize_words(reference)
    hyp_words = _normalize_words(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    n = len(ref_words)
    m = len(hyp_words)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr

    return round(float(prev[m]) / float(n), 4)


def _normalize_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return [w for w in cleaned.split() if w]


class TranscribeRequest(BaseModel):
    wav_b64: str
    language: Optional[str] = None


class TranscribeResponse(BaseModel):
    text: str
    language: str
    duration_s: float


class CompareRequest(BaseModel):
    ref_wav_b64: str
    gen_wav_b64: str
    expected_text: Optional[str] = None


class CompareResponse(BaseModel):
    ref_duration_s: float
    gen_duration_s: float
    ref_f0_median_hz: float
    ref_f0_std_semitones: float
    gen_f0_median_hz: float
    gen_f0_std_semitones: float
    speaker_similarity: float
    wer: Optional[float] = None
    gen_transcript: Optional[str] = None


class ExtractYouTubeRequest(BaseModel):
    url: str
    start_s: float = 0.0
    duration_s: float = 10.0


class ExtractYouTubeResponse(BaseModel):
    wav_b64: str
    duration_s: float


def _validate_youtube_url(url: str) -> str:
    cleaned = url.strip()
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in ("http", "https"):
        raise HTTPException(status_code=400, detail="URL scheme must be http or https")
    host = (parts.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise HTTPException(status_code=400, detail=f"Host {host!r} is not an allowed YouTube domain")
    return cleaned


def _validate_clip_window(start_s: float, duration_s: float) -> tuple[float, float]:
    if not math.isfinite(start_s) or start_s < 0.0:
        raise HTTPException(status_code=400, detail="start_s must be >= 0")
    if not math.isfinite(duration_s) or duration_s < 1.0 or duration_s > 30.0:
        raise HTTPException(status_code=400, detail="duration_s must be between 1.0 and 30.0")
    return float(start_s), float(duration_s)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(req: TranscribeRequest) -> TranscribeResponse:
    """Transcribe base64-encoded audio using faster-whisper base (CPU int8)."""
    samples, duration_s = decode_audio_16k_mono(req.wav_b64)
    text, detected_lang = run_transcription(samples, req.language)
    return TranscribeResponse(
        text=text,
        language=detected_lang,
        duration_s=round(duration_s, 3),
    )


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest) -> CompareResponse:
    """Compare reference and generated audio on duration, F0, speaker similarity, and optional WER."""
    ref_samples, ref_dur = decode_audio_16k_mono(req.ref_wav_b64)
    gen_samples, gen_dur = decode_audio_16k_mono(req.gen_wav_b64)

    ref_f0_med, ref_f0_std = estimate_f0_stats(ref_samples)
    gen_f0_med, gen_f0_std = estimate_f0_stats(gen_samples)
    similarity = compute_speaker_similarity(ref_samples, gen_samples)

    wer: Optional[float] = None
    gen_transcript: Optional[str] = None
    if req.expected_text is not None:
        gen_transcript, _ = run_transcription(gen_samples, language=None)
        wer = compute_wer(req.expected_text, gen_transcript)

    return CompareResponse(
        ref_duration_s=round(ref_dur, 3),
        gen_duration_s=round(gen_dur, 3),
        ref_f0_median_hz=ref_f0_med,
        ref_f0_std_semitones=ref_f0_std,
        gen_f0_median_hz=gen_f0_med,
        gen_f0_std_semitones=gen_f0_std,
        speaker_similarity=similarity,
        wer=wer,
        gen_transcript=gen_transcript,
    )


CLIP_PAD_TOLERANCE_S = 0.25


def _snap_clip_duration(clip_bytes: bytes, requested_duration_s: float) -> bytes:
    """Trim or zero-pad the decoded clip so its length matches the requested window exactly.

    ffmpeg frame granularity (and resampling to 24 kHz) leaves clips a few
    milliseconds short of the requested duration, e.g. 14.99 s instead of 15.00 s.
    Shortfalls within CLIP_PAD_TOLERANCE_S are padded with silence; source audio
    that genuinely ends earlier keeps its real length instead of fabricated silence.
    """
    data, sr = sf.read(io.BytesIO(clip_bytes), dtype="float32", always_2d=True)
    target_frames = int(round(float(requested_duration_s) * sr))
    if target_frames <= 0 or data.shape[0] == target_frames:
        return clip_bytes
    if data.shape[0] > target_frames:
        data = data[:target_frames]
    else:
        shortfall_s = (target_frames - data.shape[0]) / float(sr)
        if shortfall_s > CLIP_PAD_TOLERANCE_S:
            return clip_bytes
        pad = np.zeros((target_frames - data.shape[0], data.shape[1]), dtype="float32")
        data = np.concatenate([data, pad], axis=0)
    out = io.BytesIO()
    sf.write(out, data, sr, format="WAV", subtype="PCM_16")
    return out.getvalue()


@app.post("/extract-youtube", response_model=ExtractYouTubeResponse)
def extract_youtube(req: ExtractYouTubeRequest) -> ExtractYouTubeResponse:
    """Download audio from a YouTube URL with yt-dlp and extract a 24kHz mono WAV clip."""
    url = _validate_youtube_url(req.url)
    start_s, duration_s = _validate_clip_window(req.start_s, req.duration_s)

    with tempfile.TemporaryDirectory(prefix="yt-audio-") as tmpdir:
        tmp_path = Path(tmpdir)
        out_tmpl = str(tmp_path / "raw.%(ext)s")
        try:
            yt_proc = subprocess.run(
                [
                    "yt-dlp",
                    "--no-playlist",
                    "--no-warnings",
                    "-f",
                    "bestaudio",
                    "-o",
                    out_tmpl,
                    url,
                ],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=502, detail="yt-dlp timed out downloading audio") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=502, detail="yt-dlp binary not found") from exc

        if yt_proc.returncode != 0:
            err = yt_proc.stderr.decode("utf-8", errors="replace").strip()
            status = 400 if "Unsupported URL" in err or "Video unavailable" in err else 502
            raise HTTPException(status_code=status, detail=f"yt-dlp failed: {err[:300]}")

        raw_file = next((p for p in tmp_path.iterdir() if p.name.startswith("raw.") and p.is_file()), None)
        if raw_file is None:
            raise HTTPException(status_code=502, detail="yt-dlp did not produce an audio file")

        clip_path = tmp_path / "clip.wav"
        try:
            ff_proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(start_s),
                    "-t",
                    str(duration_s),
                    "-i",
                    str(raw_file),
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(clip_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=502, detail="ffmpeg timed out extracting clip") from exc

        if ff_proc.returncode != 0 or not clip_path.is_file() or clip_path.stat().st_size == 0:
            err = ff_proc.stderr.decode("utf-8", errors="replace").strip()
            raise HTTPException(status_code=502, detail=f"ffmpeg failed: {err[:300]}")

        clip_bytes = _snap_clip_duration(clip_path.read_bytes(), duration_s)
        info = sf.info(io.BytesIO(clip_bytes))
        return ExtractYouTubeResponse(
            wav_b64=base64.b64encode(clip_bytes).decode("ascii"),
            duration_s=round(float(info.duration), 3),
        )
