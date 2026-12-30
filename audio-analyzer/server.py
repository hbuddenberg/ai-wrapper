import base64
import io
import math
import re
import subprocess
import threading
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from faster_whisper import WhisperModel
from pydantic import BaseModel
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.signal import resample_poly

TARGET_SR = 16000

app = FastAPI(title="audio-analyzer", version="1.0.0")

_whisper_lock = threading.Lock()
_whisper_model: Optional[WhisperModel] = None

_encoder_lock = threading.Lock()
_voice_encoder: Optional[VoiceEncoder] = None


def get_whisper_model() -> WhisperModel:
    """Return a cached CPU int8 faster-whisper base model."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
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
