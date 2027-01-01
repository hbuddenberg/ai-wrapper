"""Audio subsystem for ai-wrapper: voice cloning, TTS routing, transcription, and comparison.

Manages:
- Voice reference storage under VOICES_DIR/<voice_id>/ (ref.wav 24kHz mono + meta.json)
- GPU TTS container (f5-tts) sharing exclusive GPU access via main's _guard/_swapping/stop_engine
- CPU TTS sidecar (qwen-tts) and CPU audio-analyzer sidecar with idle unload
- SSRF-guarded URL fetching for reference audio
"""

from __future__ import annotations

import asyncio
import base64
from email.parser import BytesParser
from email.policy import default as email_policy
import io
import json
import logging
import math
import os
import re
import shutil
import struct
import time
from typing import Any
from urllib.parse import urljoin, urlsplit
import uuid
import wave
from pathlib import Path

import httpx
import websockets
from fastapi import APIRouter, Body, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

log = logging.getLogger("ai-wrapper.audio")

TARGET_SAMPLE_RATE = 24000
AUDIO_PORT = 8080
DEFAULT_DEMO_TEXT = "Hola, esta es una muestra de prueba para escuchar cómo suena esta voz clonada."
AUDIO_GPU_CONTAINER = "audio-gpu"
AUDIO_CPU_CONTAINER = "audio-cpu"
AUDIO_ANALYZER_CONTAINER = "audio-analyzer"
F5_MODEL_CATALOG: dict[str, dict[str, str]] = {
    "es": {
        "lang": "es",
        "label": "Spanish",
        "repo": "jpgallegoar/F5-Spanish",
        "arch": "F5TTS_Base",
        "ckpt": "model_1200000.safetensors",
        "vocab": "vocab.txt",
        "dir": "f5-spanish",
    },
    "en": {
        "lang": "en",
        "label": "English",
        "repo": "SWivid/F5-TTS",
        "arch": "F5TTS_v1_Base",
        "ckpt": "F5TTS_v1_Base/model_1250000.safetensors",
        "vocab": "F5TTS_v1_Base/vocab.txt",
        "dir": "f5-en",
    },
    "de": {
        "lang": "de",
        "label": "German",
        "repo": "aihpi/F5-TTS-German",
        "arch": "F5TTS_Base",
        "ckpt": "F5TTS_Base/model_420000.safetensors",
        "vocab": "vocab.txt",
        "dir": "f5-de",
    },
    "fr": {
        "lang": "fr",
        "label": "French",
        "repo": "RASPIAUDIO/F5-French-MixedSpeakers-reduced",
        "arch": "F5TTS_Base",
        "ckpt": "model_last_reduced.pt",
        "vocab": "vocab.txt",
        "dir": "f5-fr",
    },
    "ja": {
        "lang": "ja",
        "label": "Japanese",
        "repo": "Jmica/F5TTS",
        "arch": "F5TTS_Base",
        "ckpt": "JA_21999120/model_21999120.pt",
        "vocab": "vocab.txt",
        "dir": "f5-ja",
    },
    "ru": {
        "lang": "ru",
        "label": "Russian",
        "repo": "Andreevai/f5-tts-russian-emotional",
        "arch": "F5TTS_v1_Base",
        "ckpt": "model.safetensors",
        "vocab": "vocab.txt",
        "dir": "f5-ru",
    },
}

F5_LANGUAGE_MAP: dict[str, str] = {
    "es": "f5-spanish",
    "en": "f5-en",
    "zh": "f5-en",
    "de": "f5-de",
    "fr": "f5-fr",
    "ja": "f5-ja",
    "ru": "f5-ru",
}

QWEN_TTS_REPO = "Serveurperso/Qwen3-TTS-GGUF"
QWEN_TTS_TOKENIZER = "qwen-tokenizer-12hz-Q8_0.gguf"

QWEN_LANGUAGE_NAMES: dict[str, str] = {
    "auto": "auto",
    "es": "spanish",
    "en": "english",
    "de": "german",
    "fr": "french",
    "it": "italian",
    "pt": "portuguese",
    "ja": "japanese",
    "ko": "korean",
    "ru": "russian",
    "zh": "chinese",
}


def _qwen_max_new_tokens(text: str) -> int:
    """Bound qwen-tts codec frames (12 Hz) so a bad reference cannot loop for minutes."""
    chars = len((text or "").strip())
    estimate = int(chars * 2.2) + 256
    return max(256, min(2048, estimate))


def _qwen_language_name(lang: str | None) -> str:
    """Map an ISO language code (or full name) to the codec table name qwen-tts expects."""
    raw = (lang or "auto").strip().lower()
    if raw in QWEN_LANGUAGE_NAMES:
        return QWEN_LANGUAGE_NAMES[raw]
    if raw in QWEN_LANGUAGE_NAMES.values():
        return raw
    return "auto"
QWEN_MODEL_CATALOG: dict[str, dict[str, str]] = {
    "1.7b-base-q4": {
        "id": "1.7b-base-q4",
        "label": "1.7B Base (Q4_K_M · Clone)",
        "mode": "base",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-1.7b-base-Q4_K_M.gguf",
    },
    "1.7b-base-q8": {
        "id": "1.7b-base-q8",
        "label": "1.7B Base (Q8_0 · Clone HQ)",
        "mode": "base",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-1.7b-base-Q8_0.gguf",
    },
    "0.6b-base-q4": {
        "id": "0.6b-base-q4",
        "label": "0.6B Base (Q4_K_M · Fast CPU)",
        "mode": "base",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-0.6b-base-Q4_K_M.gguf",
    },
    "1.7b-customvoice-q4": {
        "id": "1.7b-customvoice-q4",
        "label": "1.7B CustomVoice (Q4_K_M · Presets)",
        "mode": "customvoice",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-1.7b-customvoice-Q4_K_M.gguf",
    },
    "0.6b-customvoice-q4": {
        "id": "0.6b-customvoice-q4",
        "label": "0.6B CustomVoice (Q4_K_M · Fast Presets)",
        "mode": "customvoice",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
    },
    "1.7b-voicedesign-q4": {
        "id": "1.7b-voicedesign-q4",
        "label": "1.7B VoiceDesign (Q4_K_M · Text Prompt)",
        "mode": "voicedesign",
        "repo": QWEN_TTS_REPO,
        "filename": "qwen-talker-1.7b-voicedesign-Q4_K_M.gguf",
    },
}

AUDIO_MODELS = (
    "qwen-tts",
    "f5-tts",
    "f5-spanish",
    "f5-en",
    "f5-de",
    "f5-fr",
    "f5-ja",
    "f5-ru",
    "chatterbox",
    "cosyvoice",
    "zonos3",
    "fish-s2",
    "seed-vc",
    "rvc-v2",
)
# GPU-only voice-clone engines whose weights live under <models_root>/<dir>.
ENGINE_MODEL_DIRS: dict[str, str] = {
    "chatterbox": "chatterbox",
    "cosyvoice": "cosyvoice",
    "zonos3": "zonos3",
    "fish-s2": "fish-s2",
    "seed-vc": "seed-vc",
    "rvc-v2": "rvc",
}
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "on", "true", "yes")


def _env_number(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw)
    except ValueError:
        log.warning("%s=%r is not a valid number; using default %s", name, raw, default)
        return default
    if val < 0:
        log.warning("%s=%r must be >= 0; using default %s", name, raw, default)
        return default
    return val


AUDIO_ENABLED: bool = _env_bool("AUDIO_ENABLED", True)
AUDIO_DEFAULT_MODEL: str = os.getenv("AUDIO_DEFAULT_MODEL", "f5-spanish")
AUDIO_DEVICE: str = os.getenv("AUDIO_DEVICE", "auto")
QWEN_TTS_IMAGE: str = os.getenv("QWEN_TTS_IMAGE", "localhost/qwen-tts:cpu")
QWEN_TTS_GPU_IMAGE: str = os.getenv("QWEN_TTS_GPU_IMAGE", "localhost/qwen-tts:cuda")
F5_TTS_IMAGE: str = os.getenv("F5_TTS_IMAGE", "localhost/f5-tts:gpu")
AUDIO_ANALYZER_IMAGE: str = os.getenv("AUDIO_ANALYZER_IMAGE", "localhost/audio-analyzer:cpu")
CHATTERBOX_IMAGE: str = os.getenv("CHATTERBOX_IMAGE", "localhost/chatterbox:gpu")
FISH_TTS_IMAGE: str = os.getenv("FISH_TTS_IMAGE", "localhost/fish-tts:gpu")
COSYVOICE_IMAGE: str = os.getenv("COSYVOICE_IMAGE", "localhost/cosyvoice:gpu")
ZONOS3_IMAGE: str = os.getenv("ZONOS3_IMAGE", "localhost/zonos3:gpu")
FISH_S2_IMAGE: str = os.getenv("FISH_S2_IMAGE", "localhost/fish-s2:gpu")
SEED_VC_IMAGE: str = os.getenv("SEED_VC_IMAGE", "localhost/seed-vc:gpu")
RVC_IMAGE: str = os.getenv("RVC_IMAGE", "localhost/rvc:gpu")

# Declarative engine/capability registry (Local TTS Studio provider pattern).
# Insertion order is the stable response order of GET /v1/audio/engines.
# All engines are wired for synthesis; chatterbox/cosyvoice/zonos3/fish-s2 are GPU-only
# voice-clone adapters whose weights live under ENGINE_MODEL_DIRS.
AUDIO_ENGINE_PROFILES: dict[str, dict[str, Any]] = {
    "qwen-tts": {
        "label": "Qwen3-TTS",
        "device": "cpu",
        "capabilities": frozenset({"custom_voice", "voice_design", "voice_clone"}),
        "image": QWEN_TTS_IMAGE,
        "variants": tuple(QWEN_MODEL_CATALOG),
        "notes": None,
    },
    "f5-tts": {
        "label": "F5-TTS",
        "device": "gpu",
        "capabilities": frozenset({"voice_clone"}),
        "image": F5_TTS_IMAGE,
        "languages": tuple(sorted(F5_LANGUAGE_MAP)),
        "notes": None,
    },
    "chatterbox": {
        "label": "Chatterbox Multilingual",
        "device": "gpu",
        "capabilities": frozenset({"voice_clone"}),
        "image": CHATTERBOX_IMAGE,
        "notes": None,
    },
    "cosyvoice": {
        "label": "CosyVoice 3",
        "device": "gpu",
        "capabilities": frozenset({"voice_clone"}),
        "image": COSYVOICE_IMAGE,
        "notes": None,
    },
    "zonos3": {
        "label": "ZONOS3-Mini",
        "device": "gpu",
        "capabilities": frozenset({"voice_clone"}),
        "image": ZONOS3_IMAGE,
        "notes": "Apache-2.0 · 800M totales / ~100M activos · 43 idiomas · 44.1 kHz",
    },
    "fish-s2": {
        "label": "Fish S2-Pro (GGUF)",
        "device": "gpu",
        "capabilities": frozenset({"voice_clone"}),
        "image": FISH_S2_IMAGE,
        "notes": "s2.cpp GGUF · hybrid CPU/GPU offload",
    },
    "seed-vc": {
        "label": "Seed-VC (Live)",
        "device": "gpu",
        "capabilities": frozenset({"live_vc"}),
        "image": SEED_VC_IMAGE,
        "notes": "Real-time 16 kHz PCM16 voice conversion over WebSocket",
    },
    "rvc-v2": {
        "label": "RVC v2 (Trained)",
        "device": "gpu",
        "capabilities": frozenset({"live_vc"}),
        "image": RVC_IMAGE,
        "notes": "Real-time 16 kHz PCM16 voice conversion with trained .pth + FAISS index",
    },
}

AUDIO_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "cosyvoice-emotion",
        "label": "CosyVoice 3 · Emoción",
        "badge": "Timbre 0.92 · WER 0.0",
        "model": "cosyvoice",
        "device": "gpu",
        "language": "es",
        "instruct": "Habla con mucha alegría y energía.",
    },
    {
        "id": "f5-latam",
        "label": "F5-TTS · Español Latino",
        "badge": "RTF 0.63x · GPU swap",
        "model": "f5-tts",
        "device": "gpu",
        "language": "es",
        "nfe_step": 24,
        "cfg_strength": 2.0,
        "speed": 1.0,
    },
    {
        "id": "qwen-multilingual",
        "label": "Qwen3-TTS · Multilingüe",
        "badge": "CPU · 10 idiomas",
        "model": "qwen-tts",
        "device": "cpu",
        "mode": "base",
        "variant": "1.7b-base-q4",
        "language": "es",
    },
    {
        "id": "chatterbox-expressive",
        "label": "Chatterbox · Expresivo",
        "badge": "Control de exageración",
        "model": "chatterbox",
        "device": "gpu",
        "language": "es",
        "exaggeration": 0.75,
        "cfg_weight": 0.5,
    },
    {
        "id": "zonos3-hq",
        "label": "ZONOS3-Mini · 44.1 kHz",
        "badge": "44.1 kHz · 43 idiomas",
        "model": "zonos3",
        "device": "gpu",
        "language": "es",
    },
    {
        "id": "fish-s2-gguf",
        "label": "Fish S2-Pro · GGUF",
        "badge": "s2.cpp · GGUF",
        "model": "fish-s2",
        "device": "gpu",
        "language": "es",
        "temperature": 0.7,
    },
)

# Request `mode` values (legacy qwen-tts names and capability names) -> capability.
_MODE_TO_CAPABILITY: dict[str, str] = {
    "base": "voice_clone",
    "customvoice": "custom_voice",
    "voicedesign": "voice_design",
    "voice_clone": "voice_clone",
    "custom_voice": "custom_voice",
    "voice_design": "voice_design",
}
VOICES_DIR: Path = Path(os.getenv("VOICES_DIR", "~/voices")).expanduser()
AUDIO_IDLE_UNLOAD_S: float = _env_number("AUDIO_IDLE_UNLOAD_S", 900.0)
AUDIO_URL_MAX_BYTES: int = int(_env_number("AUDIO_URL_MAX_BYTES", 25 * 1024 * 1024))
AUDIO_LOAD_TIMEOUT_S: float = _env_number("AUDIO_LOAD_TIMEOUT_S", 180.0)
AUDIO_REQUEST_TIMEOUT_S: float = _env_number("AUDIO_REQUEST_TIMEOUT_S", 300.0)
TRAIN_WATCH_POLL_S: float = _env_number("AUDIO_TRAIN_WATCH_POLL_S", 2.0)

_cpu_tts_started: bool = False
_cpu_tts_variant: str | None = None
_cpu_tts_last_used: float | None = None
_cpu_tts_lock = asyncio.Lock()

_analyzer_started: bool = False
_analyzer_last_used: float | None = None
_analyzer_lock = asyncio.Lock()

_gpu_audio_container_active: bool = False

_f5_downloads: dict[str, dict[str, Any]] = {}
_f5_download_tasks: dict[str, asyncio.Task[None]] = {}
_qwen_downloads: dict[str, dict[str, Any]] = {}
_qwen_download_tasks: dict[str, asyncio.Task[None]] = {}
_qwen_tokenizer_lock = asyncio.Lock()

# Per-engine synthesis locks: concurrent GPU requests for one engine queue here
# instead of racing the audio-gpu container / VRAM swap.
_engine_locks: dict[str, asyncio.Lock] = {}

# Bound at registration time to main module so tests patching main.* work seamlessly.
_host: Any = None


def _is_enabled() -> bool:
    if not AUDIO_ENABLED:
        return False
    raw = os.getenv("AUDIO_ENABLED")
    if raw is not None and raw.strip().lower() in ("0", "off", "false", "no"):
        return False
    return True


def _require_enabled() -> None:
    if not _is_enabled():
        raise HTTPException(503, "Audio subsystem is disabled (AUDIO_ENABLED=off)")


def _audio_config_path() -> Path:
    raw = os.getenv("AUDIO_CONFIG_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    models_dir = Path("/models")
    if models_dir.is_dir() and os.access(models_dir, os.W_OK):
        return models_dir / ".audio_config.json"
    return VOICES_DIR / ".audio_config.json"


def _allowed_library_roots() -> list[str]:
    roots = ["/mnt/nasdisk", "/var/mnt/nasdisk", "/models", str(VOICES_DIR)]
    seen: set[str] = set()
    unique: list[str] = []
    for r in roots:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


def _read_library_dir() -> str | None:
    cfg_path = _audio_config_path()
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    val = data.get("library_dir")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _voices_root() -> Path:
    lib_dir = _read_library_dir()
    if lib_dir:
        return Path(lib_dir) / "voices"
    return VOICES_DIR


def _clips_root() -> Path:
    lib_dir = _read_library_dir()
    if lib_dir:
        return Path(lib_dir) / "clips"
    return VOICES_DIR / "_clips"


def _models_root() -> Path:
    if _host is not None and getattr(_host, "MODELS_DIR", None) is not None:
        return Path(_host.MODELS_DIR)
    return Path(os.getenv("MODELS_DIR", "/models"))


def _normalize_source_lang(source_lang: str | None, language: str | None = None) -> str | None:
    """Resolve source_lang/language into a faster-whisper language code or None for auto."""
    raw = source_lang if source_lang is not None else language
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    return cleaned


def _f5_catalog_by_dir(model_dir_name: str) -> dict[str, str] | None:
    for entry in F5_MODEL_CATALOG.values():
        if entry["dir"] == model_dir_name:
            return entry
    return None


def _is_f5_pack_installed(pack_dir: Path, entry: dict[str, str]) -> bool:
    """Return True if the F5 language pack has its checkpoint and vocab on disk."""
    if not pack_dir.is_dir():
        return False
    meta_path = pack_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ckpt_rel = str(meta.get("ckpt") or entry["ckpt"])
            vocab_rel = str(meta.get("vocab") or entry["vocab"])
            return (pack_dir / ckpt_rel).is_file() and (pack_dir / vocab_rel).is_file()
        except (OSError, json.JSONDecodeError):
            return False
    ckpt_candidates = (pack_dir / Path(entry["ckpt"]).name, pack_dir / entry["ckpt"])
    vocab_candidates = (pack_dir / Path(entry["vocab"]).name, pack_dir / entry["vocab"])
    has_ckpt = any(p.is_file() for p in ckpt_candidates) or any(pack_dir.glob("*.safetensors")) or any(pack_dir.glob("*.pt"))
    has_vocab = any(p.is_file() for p in vocab_candidates)
    return has_ckpt and has_vocab


def _dir_size_mb(pack_dir: Path) -> float:
    if not pack_dir.is_dir():
        return 0.0
    total = 0
    for path in pack_dir.rglob("*"):
        if path.is_file() and not path.name.endswith(".part"):
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return round(total / (1024.0 * 1024.0), 1)


def _file_size_mb(path: Path) -> float:
    if not path.is_file():
        return 0.0
    try:
        return round(path.stat().st_size / (1024.0 * 1024.0), 1)
    except OSError:
        return 0.0


def _qwen_models_dir() -> Path:
    return _models_root() / "qwen-tts"


def _is_qwen_model_installed(entry: dict[str, str]) -> bool:
    return (_qwen_models_dir() / entry["filename"]).is_file()


def _resolve_qwen_variant(variant: str | None, mode: str) -> tuple[str, dict[str, str]]:
    """Resolve an installed Qwen3-TTS variant by explicit id or first installed matching mode."""
    if variant is not None and variant.strip():
        key = variant.strip().lower()
        entry = QWEN_MODEL_CATALOG.get(key)
        if entry is None:
            raise HTTPException(
                400,
                f"Unknown qwen-tts variant {variant!r}; available: {list(QWEN_MODEL_CATALOG)}",
            )
        if not _is_qwen_model_installed(entry):
            raise HTTPException(
                400,
                f"Qwen3-TTS variant {key!r} is not installed; "
                f"download it via POST /v1/audio/catalog/qwen-tts/{key}/download",
            )
        return key, entry

    norm_mode = (mode or "base").strip().lower()
    if norm_mode not in ("base", "customvoice", "voicedesign"):
        raise HTTPException(
            400,
            f"Unsupported qwen-tts mode {mode!r}; expected 'base', 'customvoice', or 'voicedesign'",
        )
    for key, entry in QWEN_MODEL_CATALOG.items():
        if entry["mode"] == norm_mode and _is_qwen_model_installed(entry):
            return key, entry
    raise HTTPException(
        400,
        f"No installed Qwen3-TTS model for mode {norm_mode!r}; "
        "download one via POST /v1/audio/catalog/qwen-tts/<id>/download",
    )


async def _stream_hf_file(client: httpx.AsyncClient, repo: str, remote_path: str, dest: Path) -> None:
    """Download a single file from HuggingFace into dest via a .part temp file."""
    url = f"https://huggingface.co/{repo}/resolve/main/{remote_path}"
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with client.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"HuggingFace returned HTTP {resp.status_code} for {remote_path}")
            with part.open("wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


async def _download_f5_pack(lang: str) -> None:
    """Background task to download an F5 language pack (ckpt + vocab + meta.json)."""
    entry = F5_MODEL_CATALOG[lang]
    pack_dir = _models_root() / entry["dir"]
    ckpt_name = Path(entry["ckpt"]).name
    vocab_name = Path(entry["vocab"]).name
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=15.0),
        ) as client:
            await _stream_hf_file(client, entry["repo"], entry["ckpt"], pack_dir / ckpt_name)
            await _stream_hf_file(client, entry["repo"], entry["vocab"], pack_dir / vocab_name)

        meta_part = pack_dir / "meta.json.part"
        meta_path = pack_dir / "meta.json"
        meta_payload = {"arch": entry["arch"], "ckpt": ckpt_name, "vocab": vocab_name}
        meta_part.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        os.replace(meta_part, meta_path)
        _f5_downloads[lang] = {"downloading": False, "error": None}
    except asyncio.CancelledError:
        _f5_downloads[lang] = {"downloading": False, "error": "Download cancelled"}
        raise
    except Exception as exc:
        log.warning("F5 pack download failed for %s: %s", lang, exc)
        _f5_downloads[lang] = {"downloading": False, "error": str(exc)}
    finally:
        _f5_download_tasks.pop(lang, None)


async def _download_qwen_model(item_id: str) -> None:
    """Background task to download a Qwen3-TTS GGUF model and shared tokenizer."""
    entry = QWEN_MODEL_CATALOG[item_id]
    qwen_dir = _qwen_models_dir()
    tokenizer_path = qwen_dir / QWEN_TTS_TOKENIZER
    model_path = qwen_dir / entry["filename"]
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=15.0),
        ) as client:
            async with _qwen_tokenizer_lock:
                if not tokenizer_path.is_file():
                    await _stream_hf_file(client, entry["repo"], QWEN_TTS_TOKENIZER, tokenizer_path)
            await _stream_hf_file(client, entry["repo"], entry["filename"], model_path)
        _qwen_downloads[item_id] = {"downloading": False, "error": None}
    except asyncio.CancelledError:
        _qwen_downloads[item_id] = {"downloading": False, "error": "Download cancelled"}
        raise
    except Exception as exc:
        log.warning("Qwen3-TTS download failed for %s: %s", item_id, exc)
        _qwen_downloads[item_id] = {"downloading": False, "error": str(exc)}
    finally:
        _qwen_download_tasks.pop(item_id, None)


async def _unload_gpu_if_loaded(alias: str) -> None:
    """Stop the active GPU engine if it is currently serving the given alias."""
    if _host.active_alias != alias:
        return
    async with _host._guard:
        while _host._swapping:
            await _host._guard.wait_for(lambda: not _host._swapping)
        if _host.active_alias != alias:
            return
        _host._swapping = True
        try:
            while _host._inflight > 0:
                await _host._guard.wait()
        except BaseException:
            _host._swapping = False
            _host._guard.notify_all()
            raise
    try:
        await _host.stop_engine()
    finally:
        await _host._clear_swapping()


def _validate_voice_id(voice_id: str) -> str:
    if not voice_id or not _VOICE_ID_RE.match(voice_id) or ".." in voice_id:
        raise HTTPException(400, f"Invalid voice_id: {voice_id!r}")
    return voice_id


def _slugify_voice_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-._")
    if slug and _VOICE_ID_RE.match(slug):
        return slug[:64]
    return f"voice-{uuid.uuid4().hex[:8]}"


def _sanitize_category(raw: str | None) -> tuple[str, str]:
    """Return (display_label, fs_slug) for a category string."""
    label = (raw or "").strip()[:64]
    if not label:
        return "", ""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label.lower()).strip("-._")
    if not slug or ".." in slug or slug in ("_clips", "_uncategorized"):
        raise HTTPException(400, f"Invalid category: {raw!r}")
    return label, slug


def _slugify_clip_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or "").strip().lower()).strip("-._")
    prefix = slug[:48] if slug else "clip"
    cid = f"{prefix}-{uuid.uuid4().hex[:8]}"
    return cid[:64]


def _normalize_wav_24k_mono(raw_bytes: bytes) -> tuple[bytes, float]:
    """Validate PCM WAV bytes and normalize to 24 kHz 16-bit mono WAV."""
    if not raw_bytes:
        raise HTTPException(400, "Empty audio payload")
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
            frames = wf.readframes(nframes)
    except (wave.Error, EOFError) as exc:
        raise HTTPException(400, f"Audio must be a valid PCM WAV: {exc}") from exc

    if comptype != "NONE":
        raise HTTPException(400, f"Unsupported WAV compression {comptype!r}; expected PCM")
    if nchannels < 1 or framerate <= 0 or nframes <= 0:
        raise HTTPException(400, "Audio WAV has no samples")
    if sampwidth not in (1, 2, 3, 4):
        raise HTTPException(400, f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    samples = _pcm_bytes_to_floats(frames, sampwidth)
    if nchannels > 1:
        mono = [
            sum(samples[i : i + nchannels]) / nchannels
            for i in range(0, len(samples) - nchannels + 1, nchannels)
        ]
    else:
        mono = samples

    if framerate != TARGET_SAMPLE_RATE:
        mono = _resample_linear(mono, framerate, TARGET_SAMPLE_RATE)

    pcm16 = bytearray()
    for s in mono:
        clamped = max(-1.0, min(1.0, s))
        pcm16.extend(struct.pack("<h", int(round(clamped * 32767.0))))

    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(bytes(pcm16))

    duration_s = round(len(mono) / float(TARGET_SAMPLE_RATE), 3)
    return out.getvalue(), duration_s


def _pcm_bytes_to_floats(frames: bytes, sampwidth: int) -> list[float]:
    if sampwidth == 1:
        return [(b - 128) / 128.0 for b in frames]
    if sampwidth == 2:
        count = len(frames) // 2
        return [v / 32768.0 for v in struct.unpack(f"<{count}h", frames[: count * 2])]
    if sampwidth == 3:
        out = []
        for i in range(0, len(frames) - 2, 3):
            b0, b1, b2 = frames[i], frames[i + 1], frames[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            out.append(val / 8388608.0)
        return out
    count = len(frames) // 4
    return [v / 2147483648.0 for v in struct.unpack(f"<{count}i", frames[: count * 4])]


def _resample_linear(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if not samples or src_sr == dst_sr:
        return samples
    out_len = max(1, int(round(len(samples) * dst_sr / float(src_sr))))
    if len(samples) == 1:
        return [samples[0]] * out_len
    ratio = (len(samples) - 1) / float(max(1, out_len - 1))
    out: list[float] = []
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(samples):
            out.append(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac)
        else:
            out.append(samples[idx])
    return out


def _wav_duration_s(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            return (wf.getnframes() / float(sr)) if sr > 0 else 0.0
    except (wave.Error, EOFError):
        return 0.0


YOUTUBE_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
)

ADAPT_TEXT_LANGUAGES: dict[str, str] = {
    "es": "Spanish",
    "en": "English",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "ru": "Russian",
    "it": "Italian",
}

ADAPT_TEXT_REGIONS: dict[str, str] = {
    "neutral": "neutral / standard register",
    "cl": "Chile, Chilean",
    "ar": "Argentina, Rioplatense",
    "mx": "Mexico, Mexican",
    "co": "Colombia, Colombian",
    "es": "Spain, Peninsular",
    "en-us": "United States, American",
    "en-gb": "United Kingdom, British",
    "en-au": "Australia, Australian",
    "pt-br": "Brazil, Brazilian",
    "pt-pt": "Portugal, European",
    "fr-fr": "France, Metropolitan",
    "fr-ca": "Canada, Québécois",
}


def _is_youtube_url(url: str) -> bool:
    """Return True when url is an http(s) URL pointing to a YouTube domain."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    if parts.scheme.lower() not in ("http", "https"):
        return False
    return (parts.hostname or "").lower() in YOUTUBE_HOSTS


def _parse_clip_float(raw: Any, default: float, name: str) -> float:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Invalid {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise HTTPException(400, f"Invalid {name}: {raw!r}")
    return val


async def _check_audio_url(url: str) -> str:
    """Validate an http(s) audio URL against SSRF using main's DNS/IP guards."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError as exc:
        raise HTTPException(400, f"malformed audio URL: {url[:80]!r}") from exc
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise HTTPException(400, f"audio URL must be http(s): {url[:80]!r}")
    if _host.VISION_ALLOW_PRIVATE_URLS:
        return url
    try:
        addrs = await _host._host_addrs(host)
    except (OSError, UnicodeError, ValueError) as exc:
        raise HTTPException(400, f"audio URL host does not resolve: {host!r}") from exc
    if not addrs or any(_host._ip_is_private(a) for a in addrs):
        raise HTTPException(
            400,
            f"audio URL points to a private/loopback address ({parts.hostname!r}); "
            "refused (set VISION_ALLOW_PRIVATE_URLS=on to allow internal services)",
        )
    return url


async def _acquire_url_audio(raw_url: str, *, start_s: float = 0.0, duration_s: float = 10.0) -> bytes:
    """Return raw audio bytes for a direct URL or a YouTube clip (start_s/duration_s)."""
    if not raw_url:
        raise HTTPException(400, "Empty audio URL")
    if _is_youtube_url(raw_url):
        yt_res = await _call_analyzer(
            "/extract-youtube",
            {"url": raw_url, "start_s": start_s, "duration_s": duration_s},
        )
        try:
            audio = base64.b64decode(str(yt_res.get("wav_b64") or ""), validate=True)
        except Exception as exc:
            raise HTTPException(502, f"Invalid wav_b64 from audio-analyzer: {exc}") from exc
        if not audio:
            raise HTTPException(502, "audio-analyzer returned empty wav_b64")
        return audio
    return await _fetch_audio_url(raw_url)


async def _fetch_audio_url(url: str) -> bytes:
    """Download an http(s) audio file (<= AUDIO_URL_MAX_BYTES, max 3 redirects)."""
    cur = url
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _host.VISION_URL_TOTAL_DEADLINE_S
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(_host.VISION_URL_TIMEOUT_S),
            follow_redirects=False,
        ) as client:
            for _hop in range(4):
                await _check_audio_url(cur)
                async with client.stream(
                    "GET",
                    cur,
                    headers={"User-Agent": _host.VISION_USER_AGENT, "Accept": "audio/*,*/*"},
                ) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        nxt = urljoin(cur, r.headers["location"])
                        if urlsplit(cur).scheme.lower() == "https" and urlsplit(nxt).scheme.lower() != "https":
                            raise HTTPException(400, "audio URL redirected from https to http; refused")
                        cur = nxt
                        continue
                    if r.status_code != 200:
                        raise HTTPException(502, f"audio URL returned HTTP {r.status_code}")
                    buf = bytearray()
                    async for chunk in r.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > AUDIO_URL_MAX_BYTES:
                            raise HTTPException(
                                400,
                                f"audio too large (> {AUDIO_URL_MAX_BYTES // (1024 * 1024)} MiB)",
                            )
                        if loop.time() > deadline:
                            raise HTTPException(
                                504,
                                f"audio URL download took longer than {_host.VISION_URL_TOTAL_DEADLINE_S:.0f}s",
                            )
                    return bytes(buf)
            raise HTTPException(400, "audio URL redirected too many times")
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"could not download audio URL: {exc}") from exc


def _memory_limit_args() -> list[str]:
    total = _host._host_mem_total_mib()
    reserve = _host.ENGINE_RAM_RESERVE_MB
    if total and reserve > 0 and total > reserve:
        return ["--memory", f"{total - reserve}m"]
    return []


async def _wait_container_health(container: str, label: str) -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + AUDIO_LOAD_TIMEOUT_S
    async with httpx.AsyncClient() as client:
        while True:
            try:
                r = await client.get(f"http://{container}:{AUDIO_PORT}/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if loop.time() - started >= 2.0:
                rc, out, _err = await _host._podman_exec(
                    "inspect", "--format", "{{.State.Running}}", container,
                    timeout=_host.PODMAN_TIMEOUT_S,
                )
                if rc != 0 or out.strip().lower() != "true":
                    _lrc, lout, lerr = await _host._podman_exec(
                        "logs", "--tail", "5", container, timeout=_host.PODMAN_TIMEOUT_S,
                    )
                    tail = ((lout or "") + (lerr or "")).strip().splitlines()
                    detail = tail[-1] if tail else "container exited"
                    await _host._podman_exec(
                        "rm", "--ignore", "-f", container, timeout=_host.PODMAN_TIMEOUT_S
                    )
                    raise HTTPException(
                        503, f"{label} exited before becoming ready: {detail[:300]}"
                    )
            if loop.time() > deadline:
                break
            await asyncio.sleep(0.2)
    await _host._podman_exec("rm", "--ignore", "-f", container, timeout=_host.PODMAN_TIMEOUT_S)
    raise HTTPException(503, f"{label} did not become ready within {AUDIO_LOAD_TIMEOUT_S:.0f}s")


async def _start_audio_container(
    container: str,
    image: str,
    *,
    gpu: bool,
    label: str,
    env: dict[str, str] | None = None,
    extra_mounts: list[str] | None = None,
) -> None:
    await _host._podman_exec("rm", "--ignore", "-f", container, timeout=_host.PODMAN_TIMEOUT_S)
    args = ["run", "-d", "--name", container, "--network", _host.ENGINE_NETWORK]
    if gpu:
        args += ["--device", "nvidia.com/gpu=all", "--security-opt", "label=disable"]
    args += _memory_limit_args()
    models_host = _host.MODELS_HOST_DIR or "/models"
    args += ["-v", f"{models_host}:/models:ro,z"]
    if extra_mounts:
        for mount in extra_mounts:
            args += ["-v", mount]
    if env:
        for k, v in env.items():
            args += ["-e", f"{k}={v}"]
    args.append(image)
    _qwen_registered_voices.clear()
    rc, _out, err = await _host._podman_exec(*args, timeout=_host.PODMAN_TIMEOUT_S * 4)
    if rc != 0:
        raise HTTPException(503, f"{label} failed to start: {err.strip()[:300]}")
    await _wait_container_health(container, label)


_qwen_registered_voices: set[tuple[str, str]] = set()


async def _register_qwen_voice(
    variant: str,
    name: str,
    wav_b64: str,
    ref_text: str,
    container: str = AUDIO_CPU_CONTAINER,
) -> None:
    """Register a cloned voice on the running qwen-tts sidecar (idempotent per sidecar run)."""
    key = (container, variant, name)
    if key in _qwen_registered_voices:
        return
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
        ) as client:
            r = await client.post(
                f"http://{container}:{AUDIO_PORT}/v1/audio/voices",
                json={"name": name, "wav_b64": wav_b64, "ref_text": ref_text},
            )
        if r.status_code >= 400:
            raise HTTPException(502, f"qwen-tts voice registration failed: {r.text[:300]}")
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"qwen-tts sidecar unreachable: {exc}") from exc
    _qwen_registered_voices.add(key)


async def _ensure_cpu_tts_sidecar(
    image: str,
    *,
    variant: str | None = None,
    env: dict[str, str] | None = None,
    extra_mounts: list[str] | None = None,
) -> None:
    global _cpu_tts_started, _cpu_tts_variant, _cpu_tts_last_used
    now = asyncio.get_running_loop().time()
    if _cpu_tts_started and _cpu_tts_variant == variant:
        _cpu_tts_last_used = now
        return
    async with _cpu_tts_lock:
        if _cpu_tts_started and _cpu_tts_variant == variant:
            _cpu_tts_last_used = now
            return
        if _cpu_tts_started:
            await _stop_container(AUDIO_CPU_CONTAINER)
            _cpu_tts_started = False
            _cpu_tts_variant = None
        _qwen_registered_voices.clear()
        await _start_audio_container(
            AUDIO_CPU_CONTAINER,
            image,
            gpu=False,
            label="CPU audio sidecar",
            env=env,
            extra_mounts=extra_mounts,
        )
        _cpu_tts_started = True
        _cpu_tts_variant = variant
        _cpu_tts_last_used = asyncio.get_running_loop().time()


async def _stop_cpu_tts_if_variant(variant: str) -> None:
    """Stop the CPU TTS sidecar if it is currently running the given variant."""
    global _cpu_tts_started, _cpu_tts_variant, _cpu_tts_last_used
    if not _cpu_tts_started or _cpu_tts_variant != variant:
        return
    async with _cpu_tts_lock:
        if not _cpu_tts_started or _cpu_tts_variant != variant:
            return
        await _stop_container(AUDIO_CPU_CONTAINER)
        _cpu_tts_started = False
        _cpu_tts_variant = None
        _cpu_tts_last_used = None
        _qwen_registered_voices.clear()


async def _ensure_analyzer_sidecar() -> None:
    global _analyzer_started, _analyzer_last_used
    now = asyncio.get_running_loop().time()
    if _analyzer_started:
        _analyzer_last_used = now
        return
    async with _analyzer_lock:
        if _analyzer_started:
            _analyzer_last_used = now
            return
        await _start_audio_container(
            AUDIO_ANALYZER_CONTAINER,
            AUDIO_ANALYZER_IMAGE,
            gpu=False,
            label="Audio analyzer sidecar",
            env={"WHISPER_MODEL": os.environ.get("AUDIO_WHISPER_MODEL", "/models/whisper-small")},
        )
        _analyzer_started = True
        _analyzer_last_used = asyncio.get_running_loop().time()


async def _stop_container(container: str) -> None:
    await _host._podman_exec("stop", "--ignore", "-t", "2", container, timeout=_host.PODMAN_TIMEOUT_S)
    await _host._podman_exec("rm", "--ignore", "-f", container, timeout=_host.PODMAN_TIMEOUT_S)


async def stop_gpu_container() -> None:
    """Stop the GPU audio container if it was started (called from main.stop_engine)."""
    global _gpu_audio_container_active
    if not _gpu_audio_container_active:
        return
    try:
        await _stop_container(AUDIO_GPU_CONTAINER)
    finally:
        _gpu_audio_container_active = False


async def stop_idle_sidecars() -> list[str]:
    """Stop idle CPU TTS and audio-analyzer sidecars after AUDIO_IDLE_UNLOAD_S."""
    global _cpu_tts_started, _cpu_tts_variant, _cpu_tts_last_used, _analyzer_started, _analyzer_last_used
    stopped: list[str] = []
    if AUDIO_IDLE_UNLOAD_S <= 0:
        return stopped
    now = asyncio.get_running_loop().time()

    if _cpu_tts_started and _cpu_tts_last_used is not None and now - _cpu_tts_last_used >= AUDIO_IDLE_UNLOAD_S:
        log.info("CPU audio sidecar idle for %.0f s; stopping", now - _cpu_tts_last_used)
        try:
            await _stop_container(AUDIO_CPU_CONTAINER)
        except Exception as exc:
            log.warning("Failed to stop idle CPU audio sidecar: %s", exc)
        _cpu_tts_started = False
        _cpu_tts_variant = None
        _cpu_tts_last_used = None
        stopped.append(AUDIO_CPU_CONTAINER)

    if _analyzer_started and _analyzer_last_used is not None and now - _analyzer_last_used >= AUDIO_IDLE_UNLOAD_S:
        log.info("Audio analyzer sidecar idle for %.0f s; stopping", now - _analyzer_last_used)
        try:
            await _stop_container(AUDIO_ANALYZER_CONTAINER)
        except Exception as exc:
            log.warning("Failed to stop idle audio analyzer sidecar: %s", exc)
        _analyzer_started = False
        _analyzer_last_used = None
        stopped.append(AUDIO_ANALYZER_CONTAINER)

    return stopped


async def cleanup_containers() -> None:
    """Best-effort removal of all audio containers on startup/shutdown."""
    global _cpu_tts_started, _cpu_tts_variant, _cpu_tts_last_used, _analyzer_started, _analyzer_last_used, _gpu_audio_container_active
    for name in (AUDIO_GPU_CONTAINER, AUDIO_CPU_CONTAINER, AUDIO_ANALYZER_CONTAINER):
        try:
            await _host._podman_exec("rm", "--ignore", "-f", name, timeout=_host.PODMAN_TIMEOUT_S)
        except Exception as exc:
            log.warning("Cleanup of %s failed: %s", name, exc)
    _cpu_tts_started = False
    _cpu_tts_variant = None
    _cpu_tts_last_used = None
    _analyzer_started = False
    _analyzer_last_used = None
    _gpu_audio_container_active = False


def _voice_meta(vdir: Path, raw_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return voice metadata enriched with persistent demo audio and category fields."""
    if raw_meta is None:
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
    else:
        meta = dict(raw_meta)
    meta["category"] = meta.get("category") or ""
    meta["has_demo"] = (vdir / "demo.wav").is_file()
    meta["demo_text"] = meta.get("demo_text")
    meta["demo_model"] = meta.get("demo_model")
    meta["demo_language"] = meta.get("demo_language")
    meta["demo_duration_s"] = meta.get("demo_duration_s")
    meta["best_profile"] = meta.get("best_profile")
    meta["rvc_ready"] = (vdir / "rvc" / "model.pth").is_file()
    meta["cosyvoice_lora_ready"] = (vdir / "cosyvoice" / "adapter.pt").is_file()
    meta["f5_lora_ready"] = (vdir / "f5-tts" / "adapter.pt").is_file()
    meta["qwen_sft_ready"] = (
        (vdir / "qwen-tts" / "adapter.pt").is_file()
        or (vdir / "qwen-tts" / "model.gguf").is_file()
    )
    return meta


def _voice_dir(voice_id: str) -> Path:
    """Locate a voice directory under _voices_root()/<voice_id> or _voices_root()/<cat_slug>/<voice_id>."""
    _validate_voice_id(voice_id)
    root = _voices_root()
    direct = root / voice_id
    if (direct / "meta.json").is_file() or (direct / "ref.wav").is_file():
        return direct
    if root.is_dir():
        for cat_dir in sorted(root.iterdir(), key=lambda p: p.name):
            if not cat_dir.is_dir() or cat_dir.name.startswith("_"):
                continue
            cand = cat_dir / voice_id
            if (cand / "meta.json").is_file() or (cand / "ref.wav").is_file():
                return cand
    raise HTTPException(404, f"Voice {voice_id!r} not found")


def _load_voice(voice_id: str) -> tuple[dict, bytes]:
    vdir = _voice_dir(voice_id)
    wav_path = vdir / "ref.wav"
    meta_path = vdir / "meta.json"
    if not wav_path.is_file() or not meta_path.is_file():
        raise HTTPException(404, f"Voice {voice_id!r} not found")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        wav_bytes = wav_path.read_bytes()
    except OSError as exc:
        raise HTTPException(500, f"Failed to read voice {voice_id!r}: {exc}") from exc
    return meta, wav_bytes


def _load_voice_wav(voice_id: str) -> bytes:
    """Load ref.wav bytes for voice_id, raising HTTPException if invalid or missing."""
    vdir = _voice_dir(voice_id)
    wav_path = vdir / "ref.wav"
    if not wav_path.is_file():
        raise HTTPException(404, f"Voice {voice_id!r} not found")
    try:
        return wav_path.read_bytes()
    except OSError as exc:
        raise HTTPException(500, f"Failed to read voice {voice_id!r}: {exc}") from exc


def _touch_gpu_idle() -> None:
    """Refresh main's idle-unload timestamp during active GPU streaming."""
    if _host is not None and hasattr(_host, "_engine_idle_since"):
        _host._engine_idle_since = asyncio.get_running_loop().time()


def _find_clip(clip_id: str) -> tuple[Path, Path, dict[str, Any]]:
    """Locate a saved clip's JSON metadata, WAV path, and parsed metadata dict."""
    _validate_voice_id(clip_id)
    root = _clips_root()
    if root.is_dir():
        for json_path in sorted(root.rglob(f"{clip_id}.json")):
            wav_path = json_path.with_suffix(".wav")
            if json_path.is_file() and wav_path.is_file():
                try:
                    meta = json.loads(json_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise HTTPException(500, f"Failed to read clip {clip_id!r}: {exc}") from exc
                return json_path, wav_path, meta
    raise HTTPException(404, f"Clip {clip_id!r} not found")


async def _call_analyzer(path: str, payload: dict) -> dict:
    global _analyzer_started, _analyzer_last_used
    await _ensure_analyzer_sidecar()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)) as client:
            r = await client.post(f"http://{AUDIO_ANALYZER_CONTAINER}:{AUDIO_PORT}{path}", json=payload)
        _analyzer_last_used = asyncio.get_running_loop().time()
    except httpx.HTTPError as exc:
        _analyzer_started = False
        raise HTTPException(503, f"Audio analyzer sidecar unreachable: {exc}") from exc
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.text[:300])
    return r.json()


def _parse_multipart_voice(content_type: str, body: bytes) -> tuple[bytes, dict[str, str]]:
    """Parse multipart/form-data using stdlib email.parser (avoids python-multipart dependency)."""
    raw_msg = b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise HTTPException(400, "Invalid multipart/form-data payload")
    fields: dict[str, str] = {}
    file_bytes: bytes | None = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name == "file" or part.get_filename():
            file_bytes = payload
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    if file_bytes is None:
        raise HTTPException(400, "Multipart upload must include a 'file' field")
    return file_bytes, fields


def _resolve_device(model: str, device: str) -> str:
    if model in ENGINE_MODEL_DIRS or model.startswith("f5-"):
        if device in ("auto", "gpu"):
            return "gpu"
        if device == "cpu":
            raise HTTPException(400, f"{model} runs on GPU only; use device 'auto' or 'gpu'")
        raise HTTPException(400, f"Invalid device {device!r}; expected 'auto', 'cpu', or 'gpu'")
    if device == "auto":
        return "cpu" if model == "qwen-tts" else "gpu"
    if device in ("cpu", "gpu"):
        return device
    raise HTTPException(400, f"Invalid device {device!r}; expected 'auto', 'cpu', or 'gpu'")


def _image_for_model(model: str, device: str = "auto") -> str:
    if model in ENGINE_MODEL_DIRS:
        return AUDIO_ENGINE_PROFILES[model]["image"]
    if model == "qwen-tts":
        return QWEN_TTS_GPU_IMAGE if device == "gpu" else QWEN_TTS_IMAGE
    return F5_TTS_IMAGE


def _engine_for_model(model: str) -> str | None:
    """Map a request model name to its engine id in AUDIO_ENGINE_PROFILES."""
    if model in AUDIO_ENGINE_PROFILES:
        return model
    if model.startswith("f5-") and model in AUDIO_MODELS:
        return "f5-tts"
    return None


def _validate_engine_mode(engine: str, mode: str) -> None:
    """Reject a request mode the engine's capabilities do not cover (400)."""
    profile = AUDIO_ENGINE_PROFILES[engine]
    caps = profile["capabilities"]
    capability = _MODE_TO_CAPABILITY.get((mode or "base").strip().lower())
    if capability in caps:
        return
    raise HTTPException(
        400,
        f"Engine {engine!r} ({profile['label']}) does not support mode {mode!r}; "
        f"allowed modes: {sorted(caps)} ('base' is accepted for voice_clone)",
    )


def _engine_lock(engine: str) -> asyncio.Lock:
    lock = _engine_locks.get(engine)
    if lock is None:
        lock = _engine_locks[engine] = asyncio.Lock()
    return lock


def _engine_installed(engine: str) -> bool:
    if engine == "qwen-tts":
        return any(_is_qwen_model_installed(e) for e in QWEN_MODEL_CATALOG.values())
    if engine == "f5-tts":
        root = _models_root()
        return any(_is_f5_pack_installed(root / e["dir"], e) for e in F5_MODEL_CATALOG.values())
    if engine in ENGINE_MODEL_DIRS:
        return _model_dir_has_weights(_models_root() / ENGINE_MODEL_DIRS[engine])
    return False


def _model_dir_has_weights(model_dir: Path) -> bool:
    """True when model_dir holds at least one non-empty regular file (ignoring hidden/__pycache__)."""
    if not model_dir.is_dir():
        return False
    try:
        for path in model_dir.rglob("*"):
            rel_parts = path.relative_to(model_dir).parts
            if any(p.startswith(".") or p == "__pycache__" for p in rel_parts):
                continue
            if path.is_file() and path.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


def _engine_summaries() -> list[dict[str, Any]]:
    engines: list[dict[str, Any]] = []
    for engine_id, profile in AUDIO_ENGINE_PROFILES.items():
        caps = sorted(profile["capabilities"])
        engines.append(
            {
                "id": engine_id,
                "label": profile["label"],
                "device": profile["device"],
                "capabilities": caps,
                "modes": list(caps),
                "installed": _engine_installed(engine_id),
                "image": profile["image"],
                "notes": profile.get("notes"),
            }
        )
    return engines


class VoiceCreateRequest(BaseModel):
    name: str = ""
    voice_id: str | None = None
    category: str = ""
    ref_text: str = ""
    language: str | None = None
    source_lang: str | None = None
    url: str | None = None
    wav_b64: str | None = None
    start_s: float = Field(default=0.0, ge=0.0)
    duration_s: float = Field(default=10.0, ge=1.0, le=30.0)


class VoicePatchRequest(BaseModel):
    category: str | None = None
    name: str | None = None
    best_profile: dict[str, Any] | None = None


class LibraryConfigRequest(BaseModel):
    library_dir: str = ""


class ClipCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    category: str = ""
    wav_b64: str = Field(..., min_length=1)
    text: str = ""
    model: str = ""
    variant: str | None = None
    mode: str = "base"
    device: str = "auto"
    language: str = "es"
    region: str = "neutral"
    instruct: str | None = None
    voice_id: str | None = None
    voice_name: str | None = None
    speaker: str | None = None
    nfe_step: int | None = None
    speed: float | None = None
    cross_fade_duration: float | None = None
    metrics: dict[str, Any] | None = None


class ClipPatchRequest(BaseModel):
    category: str | None = None
    name: str | None = None


class SpeechRequest(BaseModel):
    model: str = AUDIO_DEFAULT_MODEL
    voice: str = ""
    input: str = Field(..., min_length=1)
    device: str = AUDIO_DEVICE
    language: str = "es"
    variant: str | None = None
    mode: str = "base"
    instruct: str | None = None
    nfe_step: int = Field(default=32, ge=1, le=128)
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    cross_fade_duration: float = Field(default=0.15, ge=0.0, le=2.0)
    cfg_strength: float | None = Field(default=None, ge=0.5, le=5.0)
    exaggeration: float | None = Field(default=None, ge=0.0, le=2.0)
    cfg_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    temperature: float | None = Field(default=None, gt=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    use_ref_text: bool = True
    analyze: bool = False


class VoiceDemoRequest(BaseModel):
    text: str | None = None
    model: str = "f5-tts"
    language: str = "es"
    device: str = "auto"
    variant: str | None = None
    instruct: str | None = None


AUTO_TUNE_CANDIDATES: dict[str, list[dict[str, Any]]] = {
    "f5-tts": [
        {"nfe_step": 32, "cfg_strength": 2.0, "speed": 1.0, "cross_fade_duration": 0.15},
        {"nfe_step": 48, "cfg_strength": 1.5, "speed": 0.96, "cross_fade_duration": 0.2},
        {"nfe_step": 64, "cfg_strength": 1.2, "speed": 0.92, "cross_fade_duration": 0.25},
    ],
    "cosyvoice": [
        {"speed": 1.0},
        {"speed": 0.95},
        {"speed": 1.05},
    ],
    "chatterbox": [
        {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "speed": 1.0},
        {"exaggeration": 0.35, "cfg_weight": 0.65, "temperature": 0.65, "speed": 0.97},
        {"exaggeration": 0.65, "cfg_weight": 0.4, "temperature": 0.75, "speed": 1.0},
    ],
    "qwen-tts": [
        {"temperature": 0.7, "top_p": 0.9, "speed": 1.0},
        {"temperature": 0.5, "top_p": 0.85, "speed": 0.97},
        {"temperature": 0.85, "top_p": 0.95, "speed": 1.0},
    ],
    "fish-s2": [
        {"temperature": 0.7, "top_p": 0.8, "speed": 1.0},
        {"temperature": 0.5, "top_p": 0.7, "speed": 0.97},
        {"temperature": 0.85, "top_p": 0.9, "speed": 1.0},
    ],
    "zonos3": [
        {"seed": 42, "speed": 1.0},
        {"seed": 1337, "speed": 0.97},
        {"seed": 2025, "speed": 1.0},
    ],
}


class AutoTuneRequest(BaseModel):
    voice: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    model: str = "f5-tts"
    device: str = "auto"
    language: str = "es"
    variant: str | None = None
    instruct: str | None = None
    region: str = "neutral"
    max_attempts: int = Field(default=3, ge=1, le=5)
    min_similarity: float = Field(default=0.85, ge=0.0, le=1.0)
    max_wer: float = Field(default=0.15, ge=0.0, le=2.0)
    max_f0_delta: float = Field(default=1.2, ge=0.0, le=12.0)
    save_profile: bool = False


class AdaptTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: str = "es"
    region: str = "neutral"
    style_note: str | None = None
    model: str | None = None


class TranscribeRequest(BaseModel):
    wav_b64: str | None = None
    voice: str | None = None
    url: str | None = None
    start_s: float = Field(default=0.0, ge=0.0)
    duration_s: float = Field(default=10.0, ge=1.0, le=30.0)
    language: str | None = None
    source_lang: str | None = None


class CompareRequest(BaseModel):
    ref_wav_b64: str | None = None
    voice: str | None = None
    gen_wav_b64: str = Field(..., min_length=1)
    expected_text: str | None = None


class TrainVoiceRequest(BaseModel):
    voice_id: str | None = None
    voice_ids: list[str] | None = None
    engine: str = Field(default="rvc-v2")
    epochs: int = Field(default=100, ge=1, le=2000)
    batch_size: int = Field(default=4, ge=1, le=32)
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0)
    f0_method: str = Field(default="rmvpe")
    sample_rate: int = Field(default=40000, ge=16000, le=48000)
    input_files: list[str] | None = None


def build_router(host: Any) -> APIRouter:
    """Create the /v1/audio/* APIRouter bound to main's shared helpers."""
    global _host
    _host = host
    router = APIRouter(prefix="/v1/audio", tags=["audio"])
    _train_jobs: dict[str, dict[str, Any]] = {}

    def _has_active_train_job() -> bool:
        return any(not meta.get("gpu_released") for meta in _train_jobs.values())

    @router.get("/status")
    async def audio_status(request: Request):
        _host.check_auth(request)
        active = _host.active_alias
        active_gpu_model = active.removeprefix("audio:") if isinstance(active, str) and active.startswith("audio:") else None
        return {
            "enabled": _is_enabled(),
            "default_model": AUDIO_DEFAULT_MODEL,
            "default_device": AUDIO_DEVICE,
            "active_gpu_model": active_gpu_model,
            "active_gpu_container": AUDIO_GPU_CONTAINER if _gpu_audio_container_active else None,
            "cpu_tts_running": _cpu_tts_started,
            "analyzer_running": _analyzer_started,
            "models": list(AUDIO_MODELS),
        }

    @router.get("/engines")
    async def list_engines(request: Request):
        _host.check_auth(request)
        _require_enabled()
        return {"engines": _engine_summaries()}

    @router.get("/presets")
    async def list_presets(request: Request):
        _host.check_auth(request)
        _require_enabled()
        return {"presets": [dict(p) for p in AUDIO_PRESETS]}

    @router.get("/library/config")
    async def get_library_config(request: Request):
        _host.check_auth(request)
        _require_enabled()
        return {
            "library_dir": _read_library_dir(),
            "voices_dir": str(_voices_root()),
            "clips_dir": str(_clips_root()),
            "allowed_roots": _allowed_library_roots(),
        }

    @router.post("/library/config")
    async def set_library_config(req: LibraryConfigRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        raw = req.library_dir.strip()
        if not raw:
            raise HTTPException(400, "library_dir must not be empty")
        candidate = Path(raw)
        if not candidate.is_absolute():
            raise HTTPException(400, "library_dir must be an absolute path")
        resolved = candidate.resolve(strict=False)
        allowed = _allowed_library_roots()
        allowed_resolved = [Path(r).resolve(strict=False) for r in allowed]
        if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_resolved):
            raise HTTPException(400, f"library_dir must be under allowed roots: {allowed}")

        voices_sub = resolved / "voices"
        clips_sub = resolved / "clips"
        try:
            voices_sub.mkdir(parents=True, exist_ok=True)
            clips_sub.mkdir(parents=True, exist_ok=True)
            if not os.access(voices_sub, os.W_OK) or not os.access(clips_sub, os.W_OK):
                raise PermissionError("voices or clips directory is not writable")
            cfg_path = _audio_config_path()
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps({"library_dir": str(resolved)}, indent=2), encoding="utf-8")
        except OSError as exc:
            raise HTTPException(400, f"library_dir is not writable: {exc}") from exc

        return {
            "library_dir": str(resolved),
            "voices_dir": str(_voices_root()),
            "clips_dir": str(_clips_root()),
            "allowed_roots": allowed,
        }

    @router.get("/voices")
    async def list_voices(request: Request, category: str | None = None):
        _host.check_auth(request)
        _require_enabled()
        root = _voices_root()
        voices: list[dict] = []
        if root.is_dir():
            for entry in sorted(root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or entry.name.startswith("_"):
                    continue
                meta_path = entry / "meta.json"
                if meta_path.is_file():
                    try:
                        voices.append(_voice_meta(entry))
                    except (OSError, json.JSONDecodeError):
                        continue
                else:
                    for sub in sorted(entry.iterdir(), key=lambda p: p.name):
                        sub_meta = sub / "meta.json"
                        if sub.is_dir() and sub_meta.is_file():
                            try:
                                voices.append(_voice_meta(sub))
                            except (OSError, json.JSONDecodeError):
                                continue
        if category is not None and category.strip():
            cat_label, cat_slug = _sanitize_category(category)
            voices = [
                v
                for v in voices
                if (v.get("category") or "").strip().lower() == cat_label.lower()
                or _sanitize_category(v.get("category"))[1] == cat_slug
            ]
        voices.sort(key=lambda v: str(v.get("voice_id") or ""))
        return {"voices": voices}

    @router.post("/voices")
    async def create_voice(request: Request):
        _host.check_auth(request)
        _require_enabled()
        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in ctype:
            raw_audio, fields = _parse_multipart_voice(request.headers["content-type"], await request.body())
            name = fields.get("name", "")
            voice_id = fields.get("voice_id") or _slugify_voice_id(name or "voice")
            category_raw = fields.get("category") or ""
            ref_text = fields.get("ref_text") or ""
            language = fields.get("language") or None
            source_lang = fields.get("source_lang")
            start_s = _parse_clip_float(fields.get("start_s"), 0.0, "start_s")
            duration_s = _parse_clip_float(fields.get("duration_s"), 10.0, "duration_s")
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(400, f"Invalid JSON body: {exc}") from exc
            if not isinstance(body, dict):
                raise HTTPException(400, "Request body must be a JSON object")
            name = str(body.get("name") or "")
            voice_id = str(body.get("voice_id") or _slugify_voice_id(name or "voice"))
            category_raw = str(body.get("category") or "")
            ref_text = str(body.get("ref_text") or "")
            language = body.get("language")
            source_lang = body.get("source_lang")
            start_s = _parse_clip_float(body.get("start_s"), 0.0, "start_s")
            duration_s = _parse_clip_float(body.get("duration_s"), 10.0, "duration_s")
            if body.get("url"):
                raw_audio = await _acquire_url_audio(
                    str(body["url"]).strip(), start_s=start_s, duration_s=duration_s
                )
            elif body.get("wav_b64"):
                try:
                    raw_audio = base64.b64decode(str(body["wav_b64"]), validate=True)
                except Exception as exc:
                    raise HTTPException(400, f"Invalid base64 wav_b64: {exc}") from exc
            else:
                raise HTTPException(400, "Provide 'wav_b64', 'url', or multipart 'file'")

        _validate_voice_id(voice_id)
        cat_label, cat_slug = _sanitize_category(category_raw)
        norm_wav, duration_s = _normalize_wav_24k_mono(raw_audio)

        if not ref_text.strip():
            tr_lang = _normalize_source_lang(source_lang, language)
            tr = await _call_analyzer(
                "/transcribe",
                {"wav_b64": base64.b64encode(norm_wav).decode("ascii"), "language": tr_lang},
            )
            ref_text = str(tr.get("text") or "").strip()
            if not language or str(language).strip().lower() == "auto":
                language = tr.get("language")

        vdir = (_voices_root() / cat_slug / voice_id) if cat_slug else (_voices_root() / voice_id)
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "ref.wav").write_bytes(norm_wav)
        meta = {
            "voice_id": voice_id,
            "name": name or voice_id,
            "category": cat_label,
            "ref_text": ref_text,
            "language": language,
            "duration_s": duration_s,
            "created_at": int(time.time()),
        }
        (vdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return JSONResponse(_voice_meta(vdir, meta), status_code=201)

    @router.patch("/voices/{voice_id}")
    async def patch_voice(voice_id: str, req: VoicePatchRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        vdir = _voice_dir(voice_id)
        meta_path = vdir / "meta.json"
        if not meta_path.is_file():
            raise HTTPException(404, f"Voice {voice_id!r} not found")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if req.name is not None:
            meta["name"] = req.name.strip() or voice_id

        if req.best_profile is not None:
            meta["best_profile"] = req.best_profile

        if req.category is not None:
            cat_label, cat_slug = _sanitize_category(req.category)
            meta["category"] = cat_label
            root = _voices_root()
            target_dir = (root / cat_slug / voice_id) if cat_slug else (root / voice_id)
            if target_dir != vdir:
                if target_dir.exists():
                    raise HTTPException(409, f"Voice {voice_id!r} already exists in target category")
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                old_parent = vdir.parent
                shutil.move(str(vdir), str(target_dir))
                if old_parent != root and old_parent.is_dir() and not any(old_parent.iterdir()):
                    old_parent.rmdir()
                vdir = target_dir
                meta_path = vdir / "meta.json"

        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return _voice_meta(vdir, meta)

    @router.get("/voices/{voice_id}/audio")
    async def get_voice_audio(voice_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        _meta, wav_bytes = _load_voice(voice_id)
        return Response(content=wav_bytes, media_type="audio/wav")

    @router.get("/voices/{voice_id}/demo")
    async def get_voice_demo(voice_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        vdir = _voice_dir(voice_id)
        demo_path = vdir / "demo.wav"
        if not demo_path.is_file():
            raise HTTPException(404, f"Demo audio for voice {voice_id!r} not found")
        return Response(content=demo_path.read_bytes(), media_type="audio/wav")

    @router.post("/voices/{voice_id}/demo")
    async def create_voice_demo(
        voice_id: str,
        request: Request,
        req: VoiceDemoRequest = Body(default_factory=VoiceDemoRequest),
    ):
        _host.check_auth(request)
        _require_enabled()
        demo_text = (req.text or "").strip() or DEFAULT_DEMO_TEXT
        synth = await _synthesize_speech(
            voice_id=voice_id,
            text=demo_text,
            model=req.model,
            device=req.device,
            language=req.language,
            variant=req.variant,
            instruct=req.instruct,
        )
        vdir = _voice_dir(voice_id)
        (vdir / "demo.wav").write_bytes(synth["wav_bytes"])
        meta_path = vdir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["demo_text"] = demo_text
        meta["demo_model"] = synth["target_model"]
        meta["demo_language"] = req.language
        meta["demo_duration_s"] = round(synth["duration_s"], 3)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return _voice_meta(vdir, meta)

    @router.delete("/voices/{voice_id}")
    async def delete_voice(voice_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        vdir = _voice_dir(voice_id)
        root = _voices_root()
        old_parent = vdir.parent
        shutil.rmtree(vdir)
        if old_parent != root and old_parent.is_dir() and not any(old_parent.iterdir()):
            old_parent.rmdir()
        return {"status": "deleted", "voice_id": voice_id}

    @router.get("/clips")
    async def list_clips(request: Request, category: str | None = None):
        _host.check_auth(request)
        _require_enabled()
        root = _clips_root()
        all_clips: list[dict[str, Any]] = []
        categories_set: set[str] = set()
        if root.is_dir():
            for json_path in sorted(root.rglob("*.json")):
                if not json_path.with_suffix(".wav").is_file():
                    continue
                try:
                    meta = json.loads(json_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(meta, dict) or not meta.get("clip_id"):
                    continue
                cat = (meta.get("category") or "").strip()
                if cat:
                    categories_set.add(cat)
                all_clips.append(meta)

        if category is not None and category.strip():
            cat_label, cat_slug = _sanitize_category(category)
            clips = [
                c
                for c in all_clips
                if (c.get("category") or "").strip().lower() == cat_label.lower()
                or _sanitize_category(c.get("category"))[1] == cat_slug
            ]
        else:
            clips = all_clips

        clips.sort(key=lambda c: (-int(c.get("created_at") or 0), str(c.get("clip_id") or "")))
        return {"clips": clips, "categories": sorted(categories_set)}

    @router.post("/clips")
    async def create_clip(req: ClipCreateRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        try:
            wav_bytes = base64.b64decode(req.wav_b64, validate=True)
        except Exception as exc:
            raise HTTPException(400, f"Invalid base64 wav_b64: {exc}") from exc
        if not wav_bytes:
            raise HTTPException(400, "Empty wav_b64 payload")

        cat_label, cat_slug = _sanitize_category(req.category)
        clip_id = _slugify_clip_id(req.name)
        target_dir = _clips_root() / (cat_slug or "_uncategorized")
        target_dir.mkdir(parents=True, exist_ok=True)

        wav_path = target_dir / f"{clip_id}.wav"
        json_path = target_dir / f"{clip_id}.json"
        wav_path.write_bytes(wav_bytes)
        meta: dict[str, Any] = {
            "clip_id": clip_id,
            "name": req.name.strip(),
            "category": cat_label,
            "text": req.text,
            "model": req.model,
            "variant": req.variant,
            "mode": req.mode,
            "device": req.device,
            "language": req.language,
            "region": req.region,
            "instruct": req.instruct,
            "voice_id": req.voice_id,
            "voice_name": req.voice_name,
            "speaker": req.speaker,
            "nfe_step": req.nfe_step,
            "speed": req.speed,
            "cross_fade_duration": req.cross_fade_duration,
            "metrics": req.metrics,
            "duration_s": round(_wav_duration_s(wav_bytes), 3),
            "created_at": int(time.time()),
        }
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return JSONResponse(meta, status_code=201)

    @router.get("/clips/{clip_id}/audio")
    async def get_clip_audio(clip_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        _json_path, wav_path, _meta = _find_clip(clip_id)
        return Response(content=wav_path.read_bytes(), media_type="audio/wav")

    @router.patch("/clips/{clip_id}")
    async def patch_clip(clip_id: str, req: ClipPatchRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        json_path, wav_path, meta = _find_clip(clip_id)

        if req.name is not None:
            cleaned_name = req.name.strip()
            if cleaned_name:
                meta["name"] = cleaned_name

        if req.category is not None:
            cat_label, cat_slug = _sanitize_category(req.category)
            meta["category"] = cat_label
            root = _clips_root()
            target_dir = root / (cat_slug or "_uncategorized")
            if target_dir != json_path.parent:
                target_dir.mkdir(parents=True, exist_ok=True)
                new_wav = target_dir / wav_path.name
                new_json = target_dir / json_path.name
                old_parent = json_path.parent
                shutil.move(str(wav_path), str(new_wav))
                shutil.move(str(json_path), str(new_json))
                if old_parent != root and old_parent.is_dir() and not any(old_parent.iterdir()):
                    old_parent.rmdir()
                json_path = new_json

        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @router.delete("/clips/{clip_id}")
    async def delete_clip(clip_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        json_path, wav_path, _meta = _find_clip(clip_id)
        root = _clips_root()
        old_parent = json_path.parent
        wav_path.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        if old_parent != root and old_parent.is_dir() and not any(old_parent.iterdir()):
            old_parent.rmdir()
        return {"status": "deleted", "clip_id": clip_id}

    @router.post("/transcribe")
    async def transcribe(req: TranscribeRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        wav_b64 = req.wav_b64
        if not wav_b64 and req.voice:
            _meta, wav_bytes = _load_voice(req.voice)
            wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
        if not wav_b64 and req.url:
            raw_audio = await _acquire_url_audio(
                req.url.strip(), start_s=req.start_s, duration_s=req.duration_s
            )
            norm_wav, _dur = _normalize_wav_24k_mono(raw_audio)
            wav_b64 = base64.b64encode(norm_wav).decode("ascii")
        if not wav_b64:
            raise HTTPException(400, "Provide 'wav_b64', 'voice', or 'url'")
        tr_lang = _normalize_source_lang(req.source_lang, req.language)
        result = await _call_analyzer("/transcribe", {"wav_b64": wav_b64, "language": tr_lang})
        if isinstance(result, dict):
            result = {**result, "wav_b64": wav_b64}
        return result

    @router.post("/compare")
    async def compare(req: CompareRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        ref_b64 = req.ref_wav_b64
        if not ref_b64 and req.voice:
            _meta, wav_bytes = _load_voice(req.voice)
            ref_b64 = base64.b64encode(wav_bytes).decode("ascii")
        if not ref_b64:
            raise HTTPException(400, "Provide 'ref_wav_b64' or 'voice'")
        return await _call_analyzer(
            "/compare",
            {"ref_wav_b64": ref_b64, "gen_wav_b64": req.gen_wav_b64, "expected_text": req.expected_text},
        )

    async def _synthesize_speech(
        *,
        voice_id: str,
        text: str,
        model: str,
        device: str,
        language: str,
        variant: str | None = None,
        mode: str = "base",
        instruct: str | None = None,
        nfe_step: int = 32,
        speed: float = 1.0,
        cross_fade_duration: float = 0.15,
        cfg_strength: float | None = None,
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        use_ref_text: bool = True,
        analyze: bool = False,
    ) -> dict[str, Any]:
        global _gpu_audio_container_active, _cpu_tts_started, _cpu_tts_last_used
        engine_id = _engine_for_model(model)
        # qwen-tts keeps its own mode validation in _resolve_qwen_variant.
        if engine_id is not None and engine_id != "qwen-tts":
            _validate_engine_mode(engine_id, mode)
        if model not in AUDIO_MODELS:
            raise HTTPException(400, f"Unsupported audio model {model!r}; available: {list(AUDIO_MODELS)}")

        if model == "f5-tts":
            lang_key = (language or "es").strip().lower()
            target_model = F5_LANGUAGE_MAP.get(lang_key)
            if not target_model:
                raise HTTPException(
                    400,
                    f"Unsupported language {language!r} for f5-tts; supported: {sorted(F5_LANGUAGE_MAP)}",
                )
            entry = _f5_catalog_by_dir(target_model)
            if entry is None or not _is_f5_pack_installed(_models_root() / target_model, entry):
                dl_lang = entry["lang"] if entry else lang_key
                raise HTTPException(
                    400,
                    f"F5 language pack for {lang_key!r} ({target_model}) is not installed; "
                    f"download it via POST /v1/audio/f5/models/{dl_lang}/download",
                )
        else:
            target_model = model

        if target_model in ENGINE_MODEL_DIRS and not _engine_installed(target_model):
            raise HTTPException(
                400,
                f"{target_model} model is not installed under /models/{ENGINE_MODEL_DIRS[target_model]}; "
                "download it first",
            )

        target_device = _resolve_device(target_model, device)
        image = _image_for_model(target_model, target_device)
        payload: dict[str, Any] = {
            "model": target_model,
            "input": text,
            "nfe_step": nfe_step,
            "speed": speed,
            "cross_fade_duration": cross_fade_duration,
        }
        qwen_variant: str | None = None
        qwen_entry: dict[str, str] | None = None
        container_env: dict[str, str] | None = None
        if target_model == "qwen-tts":
            qwen_variant, qwen_entry = _resolve_qwen_variant(variant, mode)
            container_env = {
                "MODEL_PATH": f"/models/qwen-tts/{qwen_entry['filename']}",
                "CODEC_PATH": f"/models/qwen-tts/{QWEN_TTS_TOKENIZER}",
            }

        ref_wav_b64 = ""
        ref_text = ""
        qwen_needs_voice_registration = False
        if target_model == "qwen-tts":
            payload["response_format"] = "wav"
            payload["language"] = _qwen_language_name(language)
            payload["max_new_tokens"] = _qwen_max_new_tokens(text)
            payload.pop("nfe_step", None)
            payload.pop("cross_fade_duration", None)
            if qwen_entry is not None and qwen_entry["mode"] in ("customvoice", "voicedesign"):
                if qwen_entry["mode"] == "customvoice":
                    payload["voice"] = (voice_id or "").strip() or "vivian"
                else:
                    if not instruct or not instruct.strip():
                        raise HTTPException(400, "instruct is required for qwen-tts voicedesign mode")
                if instruct and instruct.strip():
                    payload["instructions"] = instruct.strip()
            else:
                if not (voice_id or "").strip():
                    raise HTTPException(400, "voice is required for qwen-tts base mode")
                meta, ref_wav_bytes = _load_voice(voice_id.strip())
                ref_wav_b64 = base64.b64encode(ref_wav_bytes).decode("ascii")
                ref_text = str(meta.get("ref_text") or "")
                payload["voice"] = voice_id.strip()
                qwen_needs_voice_registration = True
        else:
            if not (voice_id or "").strip():
                raise HTTPException(400, "voice is required for this model/mode")
            meta, ref_wav_bytes = _load_voice(voice_id.strip())
            ref_wav_b64 = base64.b64encode(ref_wav_bytes).decode("ascii")
            payload["ref_wav_b64"] = ref_wav_b64
            if target_model.startswith("f5-") and not use_ref_text:
                payload["ref_text"] = ""
            else:
                payload["ref_text"] = str(meta.get("ref_text") or "")
            if target_model in ENGINE_MODEL_DIRS:
                payload["language"] = language
                payload["speed"] = speed
                payload.pop("nfe_step", None)
                payload.pop("cross_fade_duration", None)
                if target_model == "cosyvoice" and instruct and instruct.strip():
                    payload["instruct"] = instruct.strip()

        target_engine = _engine_for_model(target_model)
        gpu_extra_mounts: list[str] | None = None
        cpu_extra_mounts: list[str] | None = None
        if target_engine in ("cosyvoice", "f5-tts") and (voice_id or "").strip():
            voices_root = _voices_root()
            gpu_extra_mounts = [f"{voices_root}:/voices:rw,z"]
            vdir = _voice_dir(voice_id.strip())
            adapter_sub = "cosyvoice" if target_engine == "cosyvoice" else "f5-tts"
            adapter_file = vdir / adapter_sub / "adapter.pt"
            if adapter_file.is_file():
                payload["adapter_path"] = f"/voices/{adapter_file.relative_to(voices_root).as_posix()}"
        elif target_engine == "qwen-tts" and (voice_id or "").strip():
            try:
                vdir = _voice_dir(voice_id.strip())
            except HTTPException:
                vdir = None
            if vdir is not None:
                voices_root = _voices_root()
                qwen_adapter = vdir / "qwen-tts" / "adapter.pt"
                qwen_gguf = vdir / "qwen-tts" / "model.gguf"
                if qwen_adapter.is_file() or qwen_gguf.is_file():
                    mounts = [f"{voices_root}:/voices:rw,z"]
                    gpu_extra_mounts = mounts
                    cpu_extra_mounts = mounts
                    if qwen_adapter.is_file():
                        payload["adapter_path"] = f"/voices/{qwen_adapter.relative_to(voices_root).as_posix()}"
                    if qwen_gguf.is_file():
                        payload["gguf_path"] = f"/voices/{qwen_gguf.relative_to(voices_root).as_posix()}"

        for param_name, param_val, allowed_engines in (
            ("cfg_strength", cfg_strength, frozenset({"f5-tts"})),
            ("exaggeration", exaggeration, frozenset({"chatterbox"})),
            ("cfg_weight", cfg_weight, frozenset({"chatterbox"})),
            ("temperature", temperature, frozenset({"chatterbox", "fish-s2", "qwen-tts"})),
            ("top_p", top_p, frozenset({"fish-s2", "qwen-tts"})),
            ("seed", seed, frozenset({"zonos3"})),
        ):
            if param_val is not None and target_engine in allowed_engines:
                payload[param_name] = param_val

        t0 = time.perf_counter()
        if target_device == "gpu":
            if _has_active_train_job():
                raise HTTPException(
                    409,
                    "A voice training job is currently active on the GPU; wait for it to finish or cancel it before running GPU speech synthesis",
                )
            alias = f"audio:qwen-tts:{qwen_variant}" if qwen_variant else f"audio:{target_model}"

            async def _start_gpu() -> None:
                global _gpu_audio_container_active
                await _start_audio_container(
                    AUDIO_GPU_CONTAINER,
                    image,
                    gpu=True,
                    label=f"GPU audio engine ({target_model})",
                    env=container_env,
                    extra_mounts=gpu_extra_mounts,
                )
                _gpu_audio_container_active = True

            async with _engine_lock(engine_id or target_model):
                await _host.acquire_audio_gpu(alias, _start_gpu)
                try:
                    if qwen_needs_voice_registration:
                        await _register_qwen_voice(
                            qwen_variant or "qwen-tts",
                            voice_id.strip(),
                            ref_wav_b64,
                            ref_text,
                            container=AUDIO_GPU_CONTAINER,
                        )
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
                    ) as client:
                        r = await client.post(
                            f"http://{AUDIO_GPU_CONTAINER}:{AUDIO_PORT}/v1/audio/speech",
                            json=payload,
                        )
                except httpx.HTTPError as exc:
                    raise HTTPException(503, f"GPU audio engine unreachable: {exc}") from exc
                finally:
                    await _host.release_engine()
        else:
            await _ensure_cpu_tts_sidecar(
                image,
                variant=qwen_variant,
                env=container_env,
                extra_mounts=cpu_extra_mounts,
            )
            try:
                if qwen_needs_voice_registration:
                    await _register_qwen_voice(
                        qwen_variant or "qwen-tts",
                        voice_id.strip(),
                        ref_wav_b64,
                        ref_text,
                    )
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
                ) as client:
                    r = await client.post(
                        f"http://{AUDIO_CPU_CONTAINER}:{AUDIO_PORT}/v1/audio/speech",
                        json=payload,
                    )
                _cpu_tts_last_used = asyncio.get_running_loop().time()
            except httpx.HTTPError as exc:
                _cpu_tts_started = False
                raise HTTPException(503, f"CPU audio sidecar unreachable: {exc}") from exc

        if r.status_code >= 400:
            raise HTTPException(r.status_code, r.text[:300])

        gen_time_s = time.perf_counter() - t0
        wav_bytes = r.content
        duration_s = float(r.headers.get("X-Audio-Duration-S") or _wav_duration_s(wav_bytes))
        upstream_gen = r.headers.get("X-Gen-Time-S")
        if upstream_gen is not None:
            try:
                gen_time_s = float(upstream_gen)
            except ValueError:
                pass
        rtf = (gen_time_s / duration_s) if duration_s > 0 else 0.0
        upstream_rtf = r.headers.get("X-RTF")
        if upstream_rtf is not None:
            try:
                rtf = float(upstream_rtf)
            except ValueError:
                pass

        return {
            "wav_bytes": wav_bytes,
            "duration_s": duration_s,
            "gen_time_s": gen_time_s,
            "rtf": rtf,
            "target_model": target_model,
            "target_device": target_device,
            "ref_wav_b64": ref_wav_b64,
            "metrics": (
                await _call_analyzer(
                    "/compare",
                    {
                        "ref_wav_b64": ref_wav_b64,
                        "gen_wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "expected_text": text,
                    },
                )
                if analyze and ref_wav_b64
                else None
            ),
        }

    def _extract_f0_delta(metrics: dict[str, Any]) -> float:
        """Compute absolute F0 median delta in semitones from analyzer metrics."""
        if metrics.get("f0_delta") is not None:
            return abs(float(metrics["f0_delta"]))
        if metrics.get("f0_delta_semitones") is not None:
            return abs(float(metrics["f0_delta_semitones"]))
        ref_f0 = metrics.get("ref_f0_median_hz")
        gen_f0 = metrics.get("gen_f0_median_hz")
        if ref_f0 is not None and gen_f0 is not None and float(ref_f0) > 0 and float(gen_f0) > 0:
            return abs(12.0 * math.log2(float(gen_f0) / float(ref_f0)))
        return 0.0

    def _score_auto_tune_attempt(
        metrics: dict[str, Any], req: AutoTuneRequest
    ) -> tuple[bool, float, dict[str, Any]]:
        """Evaluate quality thresholds and composite score for one auto-tune attempt."""
        sim = float(metrics["speaker_similarity"]) if metrics.get("speaker_similarity") is not None else 0.0
        wer = float(metrics["wer"]) if metrics.get("wer") is not None else 1.0
        f0_delta = _extract_f0_delta(metrics)
        passed = sim >= req.min_similarity and wer <= req.max_wer and f0_delta <= req.max_f0_delta
        score = sim - 0.5 * wer - 0.1 * f0_delta
        scored_metrics = {
            **metrics,
            "f0_delta_semitones": round(f0_delta, 4),
            "score": round(score, 6),
            "passed": passed,
        }
        return passed, score, scored_metrics

    @router.post("/speech")
    async def speech(req: SpeechRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()

        synth = await _synthesize_speech(
            voice_id=req.voice,
            text=req.input,
            model=req.model,
            device=req.device,
            language=req.language,
            variant=req.variant,
            mode=req.mode,
            instruct=req.instruct,
            nfe_step=req.nfe_step,
            speed=req.speed,
            cross_fade_duration=req.cross_fade_duration,
            cfg_strength=req.cfg_strength,
            exaggeration=req.exaggeration,
            cfg_weight=req.cfg_weight,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
            use_ref_text=req.use_ref_text,
            analyze=req.analyze,
        )
        wav_bytes = synth["wav_bytes"]
        headers = {
            "X-Audio-Duration-S": f"{synth['duration_s']:.3f}",
            "X-Gen-Time-S": f"{synth['gen_time_s']:.3f}",
            "X-RTF": f"{synth['rtf']:.3f}",
            "X-Audio-Model": synth["target_model"],
            "X-Audio-Device": synth["target_device"],
        }

        if synth["metrics"] is not None:
            headers["X-Audio-Metrics"] = json.dumps(synth["metrics"])

        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    @router.post("/auto-tune")
    async def auto_tune(req: AutoTuneRequest, request: Request):
        """Run deterministic sequential parameter tuning for voice cloning."""
        _host.check_auth(request)
        _require_enabled()

        voice_id = req.voice.strip()
        vdir = _voice_dir(voice_id)
        engine_id = _engine_for_model(req.model)
        if req.model not in AUDIO_MODELS or engine_id is None:
            raise HTTPException(400, f"Unsupported audio model {req.model!r}; available: {list(AUDIO_MODELS)}")

        candidates = AUTO_TUNE_CANDIDATES.get(engine_id, [{}])[: req.max_attempts]
        results: list[dict[str, Any]] = []
        best_idx: int | None = None

        for idx, params in enumerate(candidates):
            synth = await _synthesize_speech(
                voice_id=voice_id,
                text=req.input,
                model=req.model,
                device=req.device,
                language=req.language,
                instruct=req.instruct,
                analyze=True,
                **params,
            )
            metrics = synth.get("metrics") or {}
            passed, score, scored_metrics = _score_auto_tune_attempt(metrics, req)
            entry = {
                "attempt_index": idx,
                "params": dict(params),
                "metrics": scored_metrics,
                "score": round(score, 6),
                "passed": passed,
                "wav_bytes": synth["wav_bytes"],
            }
            results.append(entry)
            if passed:
                best_idx = idx
                break

        if best_idx is None:
            best_idx = max(range(len(results)), key=lambda i: (results[i]["score"], -i))

        best = results[best_idx]
        if req.save_profile:
            meta_path = vdir / "meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["best_profile"] = {
                    "model": req.model,
                    "language": req.language,
                    "region": req.region,
                    "params": best["params"],
                    "metrics": best["metrics"],
                    "score": best["score"],
                    "passed": best["passed"],
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            "passed": best["passed"],
            "attempts_run": len(results),
            "best_attempt_index": best_idx,
            "best_params": best["params"],
            "best_metrics": best["metrics"],
            "wav_b64": base64.b64encode(best["wav_bytes"]).decode("ascii"),
            "history": [
                {
                    "attempt_index": r["attempt_index"],
                    "params": r["params"],
                    "metrics": r["metrics"],
                    "score": r["score"],
                    "passed": r["passed"],
                }
                for r in results
            ],
        }

    @router.post("/adapt-text")
    async def adapt_text(req: AdaptTextRequest, request: Request):
        _host.check_auth(request)
        _require_enabled()
        lang_key = req.language.strip().lower()
        if lang_key not in ADAPT_TEXT_LANGUAGES:
            raise HTTPException(
                400,
                f"Unsupported language {req.language!r}; supported: {list(ADAPT_TEXT_LANGUAGES)}",
            )
        region_key = req.region.strip().lower()
        if region_key not in ADAPT_TEXT_REGIONS:
            raise HTTPException(
                400,
                f"Unsupported region {req.region!r}; supported: {list(ADAPT_TEXT_REGIONS)}",
            )
        has_style_note = bool(req.style_note and req.style_note.strip())
        if lang_key == "es" and region_key == "neutral" and not has_style_note:
            return {"text": req.text, "language": lang_key, "region": region_key, "model": None}

        active = _host.active_alias
        requested_model = (req.model or "").strip() or None
        registry = _host.scan_registry()
        candidates = [
            alias
            for alias in registry
            if alias != "vision-sidecar" and not alias.startswith(("__audio__:", "audio:"))
        ]
        if requested_model:
            if requested_model not in registry:
                raise HTTPException(
                    400,
                    f"Unknown model {requested_model!r}; available: {candidates}",
                )
            model = requested_model
        elif isinstance(active, str) and active and not active.startswith(("__audio__:", "audio:")):
            model = active
        elif candidates:
            model = candidates[0]
        else:
            raise HTTPException(503, "No chat model available for text adaptation")

        lang_name = ADAPT_TEXT_LANGUAGES[lang_key]
        region_desc = ADAPT_TEXT_REGIONS[region_key]
        system_prompt = (
            f"Rewrite or translate the text into {lang_name} ({region_desc}) using natural "
            "local idioms, vocabulary, and phrasing where appropriate. Preserve the original "
            "meaning and natural punctuation suitable for text-to-speech. Return ONLY the "
            "adapted text with no surrounding quotes, markdown, or commentary."
        )
        if has_style_note:
            system_prompt += f" Style note: {req.style_note.strip()}"

        headers: dict[str, str] = {}
        auth_header = request.headers.get("authorization")
        if auth_header:
            headers["Authorization"] = auth_header

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
            ) as client:
                r = await client.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": req.text},
                        ],
                        "temperature": 0.7,
                    },
                )
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"LLM chat completion unreachable: {exc}") from exc

        if r.status_code >= 400:
            raise HTTPException(r.status_code, r.text[:300])

        data = r.json()
        try:
            adapted = str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise HTTPException(502, "Unexpected chat completion response format") from exc
        if not adapted:
            raise HTTPException(502, "LLM returned empty adapted text")

        return {"text": adapted, "language": lang_key, "region": region_key, "model": model}

    @router.get("/f5/models")
    async def list_f5_models(request: Request):
        _host.check_auth(request)
        _require_enabled()
        root = _models_root()
        models: list[dict[str, Any]] = []
        for entry in F5_MODEL_CATALOG.values():
            lang = entry["lang"]
            pack_dir = root / entry["dir"]
            installed = _is_f5_pack_installed(pack_dir, entry)
            dl_state = _f5_downloads.get(lang, {})
            models.append(
                {
                    "lang": lang,
                    "label": entry["label"],
                    "repo": entry["repo"],
                    "dir": entry["dir"],
                    "installed": installed,
                    "size_mb": _dir_size_mb(pack_dir) if installed else 0.0,
                    "downloading": bool(dl_state.get("downloading", False)),
                    "error": dl_state.get("error"),
                }
            )
        return {"models": models}

    @router.post("/f5/models/{lang}/download")
    async def download_f5_model(lang: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        key = lang.strip().lower()
        entry = F5_MODEL_CATALOG.get(key)
        if entry is None:
            raise HTTPException(404, f"Unknown F5 language pack: {lang!r}")

        dl_state = _f5_downloads.get(key, {})
        if dl_state.get("downloading"):
            return JSONResponse(
                {
                    "status": "downloading",
                    "lang": key,
                    "dir": entry["dir"],
                    "repo": entry["repo"],
                    "downloading": True,
                    "error": dl_state.get("error"),
                },
                status_code=202,
            )

        _f5_downloads[key] = {"downloading": True, "error": None}
        task = asyncio.create_task(_download_f5_pack(key))
        _f5_download_tasks[key] = task
        return JSONResponse(
            {
                "status": "downloading",
                "lang": key,
                "dir": entry["dir"],
                "repo": entry["repo"],
                "downloading": True,
                "error": None,
            },
            status_code=202,
        )

    @router.delete("/f5/models/{lang}")
    async def delete_f5_model(lang: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        key = lang.strip().lower()
        entry = F5_MODEL_CATALOG.get(key)
        if entry is None:
            raise HTTPException(404, f"Unknown F5 language pack: {lang!r}")

        task = _f5_download_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        await _unload_gpu_if_loaded(f"audio:{entry['dir']}")

        pack_dir = _models_root() / entry["dir"]
        if not pack_dir.exists():
            _f5_downloads.pop(key, None)
            raise HTTPException(404, f"F5 language pack {key!r} is not installed")
        shutil.rmtree(pack_dir)
        _f5_downloads.pop(key, None)
        return {"status": "deleted", "lang": key, "dir": entry["dir"]}

    @router.get("/catalog/{engine}")
    async def list_catalog(engine: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        eng = engine.strip().lower()
        if eng == "f5-tts":
            root = _models_root()
            items: list[dict[str, Any]] = []
            for entry in F5_MODEL_CATALOG.values():
                lang = entry["lang"]
                pack_dir = root / entry["dir"]
                installed = _is_f5_pack_installed(pack_dir, entry)
                dl_state = _f5_downloads.get(lang, {})
                items.append(
                    {
                        "id": lang,
                        "label": entry["label"],
                        "repo": entry["repo"],
                        "dir": entry["dir"],
                        "installed": installed,
                        "size_mb": _dir_size_mb(pack_dir) if installed else 0.0,
                        "downloading": bool(dl_state.get("downloading", False)),
                        "error": dl_state.get("error"),
                    }
                )
            return {"engine": eng, "items": items}
        if eng == "qwen-tts":
            qwen_dir = _qwen_models_dir()
            items = []
            for entry in QWEN_MODEL_CATALOG.values():
                item_id = entry["id"]
                model_path = qwen_dir / entry["filename"]
                installed = _is_qwen_model_installed(entry)
                dl_state = _qwen_downloads.get(item_id, {})
                items.append(
                    {
                        "id": item_id,
                        "label": entry["label"],
                        "mode": entry["mode"],
                        "repo": entry["repo"],
                        "filename": entry["filename"],
                        "installed": installed,
                        "size_mb": _file_size_mb(model_path) if installed else 0.0,
                        "downloading": bool(dl_state.get("downloading", False)),
                        "error": dl_state.get("error"),
                    }
                )
            return {"engine": eng, "items": items}
        raise HTTPException(404, f"Unknown audio engine catalog: {engine!r}")

    @router.post("/catalog/{engine}/{item_id}/download")
    async def download_catalog_item(engine: str, item_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        eng = engine.strip().lower()
        key = item_id.strip().lower()
        if eng == "f5-tts":
            entry = F5_MODEL_CATALOG.get(key)
            if entry is None:
                raise HTTPException(404, f"Unknown F5 language pack: {item_id!r}")
            dl_state = _f5_downloads.get(key, {})
            if not dl_state.get("downloading"):
                _f5_downloads[key] = {"downloading": True, "error": None}
                _f5_download_tasks[key] = asyncio.create_task(_download_f5_pack(key))
            return JSONResponse(
                {
                    "status": "downloading",
                    "engine": eng,
                    "id": key,
                    "dir": entry["dir"],
                    "repo": entry["repo"],
                    "downloading": True,
                    "error": _f5_downloads[key].get("error"),
                },
                status_code=202,
            )
        if eng == "qwen-tts":
            entry = QWEN_MODEL_CATALOG.get(key)
            if entry is None:
                raise HTTPException(404, f"Unknown Qwen3-TTS model: {item_id!r}")
            dl_state = _qwen_downloads.get(key, {})
            if not dl_state.get("downloading"):
                _qwen_downloads[key] = {"downloading": True, "error": None}
                _qwen_download_tasks[key] = asyncio.create_task(_download_qwen_model(key))
            return JSONResponse(
                {
                    "status": "downloading",
                    "engine": eng,
                    "id": key,
                    "filename": entry["filename"],
                    "repo": entry["repo"],
                    "downloading": True,
                    "error": _qwen_downloads[key].get("error"),
                },
                status_code=202,
            )
        raise HTTPException(404, f"Unknown audio engine catalog: {engine!r}")

    @router.delete("/catalog/{engine}/{item_id}")
    async def delete_catalog_item(engine: str, item_id: str, request: Request):
        _host.check_auth(request)
        _require_enabled()
        eng = engine.strip().lower()
        key = item_id.strip().lower()
        if eng == "f5-tts":
            entry = F5_MODEL_CATALOG.get(key)
            if entry is None:
                raise HTTPException(404, f"Unknown F5 language pack: {item_id!r}")
            task = _f5_download_tasks.pop(key, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            await _unload_gpu_if_loaded(f"audio:{entry['dir']}")
            pack_dir = _models_root() / entry["dir"]
            if not pack_dir.exists():
                _f5_downloads.pop(key, None)
                raise HTTPException(404, f"F5 language pack {key!r} is not installed")
            shutil.rmtree(pack_dir)
            _f5_downloads.pop(key, None)
            return {"status": "deleted", "engine": eng, "id": key, "dir": entry["dir"]}
        if eng == "qwen-tts":
            entry = QWEN_MODEL_CATALOG.get(key)
            if entry is None:
                raise HTTPException(404, f"Unknown Qwen3-TTS model: {item_id!r}")
            task = _qwen_download_tasks.pop(key, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            await _unload_gpu_if_loaded(f"audio:qwen-tts:{key}")
            await _stop_cpu_tts_if_variant(key)
            model_path = _qwen_models_dir() / entry["filename"]
            if not model_path.is_file():
                _qwen_downloads.pop(key, None)
                raise HTTPException(404, f"Qwen3-TTS model {key!r} is not installed")
            model_path.unlink()
            _qwen_downloads.pop(key, None)
            return {"status": "deleted", "engine": eng, "id": key, "filename": entry["filename"]}
        raise HTTPException(404, f"Unknown audio engine catalog: {engine!r}")

    @router.websocket("/live")
    async def live_voice_conversion(websocket: WebSocket) -> None:
        """Real-time streaming voice conversion relay to seed-vc or rvc-v2 GPU container."""
        await websocket.accept()
        try:
            _host.check_auth(websocket)
            _require_enabled()
        except HTTPException as exc:
            try:
                await websocket.send_text(json.dumps({"type": "error", "detail": str(exc.detail)}))
            finally:
                await websocket.close(code=1008)
            return

        try:
            init_text = await websocket.receive_text()
            cfg = json.loads(init_text)
            if not isinstance(cfg, dict):
                raise ValueError("Handshake must be a JSON object")

            engine = str(cfg.get("engine") or "seed-vc").strip()
            if engine not in ("seed-vc", "rvc-v2"):
                raise ValueError(f"Unsupported live_vc engine: {engine!r}")

            voice_id = str(cfg.get("voice_id") or "").strip()
            if not voice_id:
                raise ValueError("voice_id is required")

            if engine == "seed-vc":
                ref_wav_bytes = _load_voice_wav(voice_id)
                upstream_cfg: dict[str, Any] = {
                    "ref_audio_b64": base64.b64encode(ref_wav_bytes).decode("ascii"),
                    "sample_rate": int(cfg.get("sample_rate", 16000)),
                    "f0_condition": bool(cfg.get("f0_condition", True)),
                    "pitch_shift": float(cfg.get("pitch_shift", 0.0)),
                    "diffusion_steps": int(cfg.get("diffusion_steps", 10)),
                    "inference_cfg_rate": float(cfg.get("inference_cfg_rate", 0.7)),
                }
                for opt_key in ("auto_f0_adjust", "chunk_ms", "overlap_ms", "emit_metrics"):
                    if opt_key in cfg:
                        upstream_cfg[opt_key] = cfg[opt_key]
                target_image = SEED_VC_IMAGE
                gpu_alias = "audio:seed-vc"
                extra_mounts = None
            else:
                vdir = _voice_dir(voice_id)
                rvc_dir = vdir / "rvc"
                model_file = rvc_dir / "model.pth"
                if not model_file.is_file():
                    raise ValueError(
                        f"Voice {voice_id!r} has not been trained for RVC yet (missing rvc/model.pth)"
                    )
                rel = vdir.relative_to(_voices_root()).as_posix()
                index_file = rvc_dir / "added.index"
                upstream_cfg = {
                    "model_path": f"/voices/{rel}/rvc/model.pth",
                    "index_path": f"/voices/{rel}/rvc/added.index" if index_file.is_file() else None,
                    "sample_rate": int(cfg.get("sample_rate", 16000)),
                    "pitch_shift": float(cfg.get("pitch_shift", 0.0)),
                    "index_rate": float(cfg.get("index_rate", 0.75)),
                    "protect": float(cfg.get("protect", 0.33)),
                    "f0_method": str(cfg.get("f0_method") or "fcpe"),
                }
                for opt_key in ("chunk_ms", "overlap_ms", "emit_metrics"):
                    if opt_key in cfg:
                        upstream_cfg[opt_key] = cfg[opt_key]
                target_image = RVC_IMAGE
                gpu_alias = "audio:rvc-v2"
                extra_mounts = [f"{_voices_root()}:/voices:rw,z"]
        except WebSocketDisconnect:
            return
        except HTTPException as exc:
            await websocket.send_text(json.dumps({"type": "error", "detail": str(exc.detail)}))
            await websocket.close(code=1008)
            return
        except Exception as exc:
            await websocket.send_text(json.dumps({"type": "error", "detail": str(exc)}))
            await websocket.close(code=1008)
            return

        async def _start_gpu() -> None:
            global _gpu_audio_container_active
            await _start_audio_container(
                AUDIO_GPU_CONTAINER,
                target_image,
                gpu=True,
                label=f"GPU audio engine ({engine})",
                extra_mounts=extra_mounts,
            )
            _gpu_audio_container_active = True

        try:
            await _host.acquire_audio_gpu(gpu_alias, _start_gpu)
        except Exception as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            try:
                await websocket.send_text(json.dumps({"type": "error", "detail": str(detail)}))
                await websocket.close(code=1011)
            except Exception:
                pass
            return

        upstream_url = f"ws://{AUDIO_GPU_CONTAINER}:{AUDIO_PORT}/ws/live"
        try:
            async with websockets.connect(
                upstream_url,
                open_timeout=10.0,
                max_size=None,
            ) as upstream_ws:
                await upstream_ws.send(json.dumps(upstream_cfg))
                _touch_gpu_idle()

                async def _client_to_upstream() -> None:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        _touch_gpu_idle()
                        if msg.get("bytes") is not None:
                            await upstream_ws.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await upstream_ws.send(msg["text"])

                async def _upstream_to_client() -> None:
                    async for message in upstream_ws:
                        _touch_gpu_idle()
                        if isinstance(message, bytes):
                            await websocket.send_bytes(message)
                        else:
                            await websocket.send_text(message)

                t_in = asyncio.create_task(_client_to_upstream())
                t_out = asyncio.create_task(_upstream_to_client())
                try:
                    _done, pending = await asyncio.wait(
                        {t_in, t_out},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for task in _done:
                        exc = task.exception()
                        if exc is not None and not isinstance(
                            exc, (WebSocketDisconnect, websockets.exceptions.ConnectionClosed)
                        ):
                            raise exc
                finally:
                    for task in (t_in, t_out):
                        if not task.done():
                            task.cancel()
        except (WebSocketDisconnect, websockets.exceptions.ConnectionClosed):
            pass
        except Exception as exc:
            try:
                await websocket.send_text(
                    json.dumps({"type": "error", "detail": f"{engine} stream error: {exc}"})
                )
                await websocket.close(code=1011)
            except Exception:
                pass
        finally:
            await _host.release_engine()
            try:
                await websocket.close()
            except Exception:
                pass

    def _collect_voice_train_wavs(vdir: Path, input_files: list[str] | None) -> list[Path]:
        if input_files:
            resolved: list[Path] = []
            vdir_res = vdir.resolve()
            for rel in input_files:
                cand = (vdir / rel).resolve()
                if not cand.is_relative_to(vdir_res) or not cand.is_file():
                    raise HTTPException(400, f"Invalid or missing training WAV: {rel!r}")
                resolved.append(cand)
            return resolved

        wavs: list[Path] = []
        ref_wav = vdir / "ref.wav"
        if ref_wav.is_file():
            wavs.append(ref_wav)
        originals_dir = vdir / "originals"
        if originals_dir.is_dir():
            for p in sorted(originals_dir.rglob("*.wav")):
                if p.is_file():
                    wavs.append(p)
        if not wavs:
            raise HTTPException(400, f"No training WAV files found for voice {vdir.name!r}")
        return wavs

    def _map_train_paths(data: dict[str, Any]) -> dict[str, Any]:
        out = dict(data)
        voices_root = _voices_root()
        for key in ("model_path", "index_path", "adapter_path", "gguf_path"):
            val = out.get(key)
            if isinstance(val, str) and val.startswith("/voices/"):
                rel = val[len("/voices/") :]
                out[key] = str(voices_root / rel)
        return out

    async def _release_train_gpu(job_id: str, meta: dict[str, Any] | None = None) -> None:
        target = meta if meta is not None else _train_jobs.get(job_id)
        if target and not target.get("gpu_released"):
            target["gpu_released"] = True
            await _host.release_engine()
        if target:
            watcher = target.get("watcher")
            if watcher is not None and not watcher.done() and watcher is not asyncio.current_task():
                watcher.cancel()

    async def _watch_train_job(job_id: str, meta: dict[str, Any]) -> None:
        container = str(meta.get("container") or AUDIO_GPU_CONTAINER)
        should_release = True
        try:
            while not meta.get("gpu_released"):
                await asyncio.sleep(TRAIN_WATCH_POLL_S)
                if meta.get("gpu_released"):
                    break
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
                ) as client:
                    r = await client.get(f"http://{container}:{AUDIO_PORT}/train/{job_id}")
                if r.status_code == 404 or r.status_code >= 400:
                    break
                data = r.json()
                if data.get("status") in ("completed", "failed", "cancelled"):
                    break
                _touch_gpu_idle()
        except asyncio.CancelledError:
            should_release = False
        except httpx.HTTPError:
            pass
        except Exception:
            pass
        finally:
            if should_release:
                await _release_train_gpu(job_id, meta)

    @router.post("/train", status_code=202)
    async def start_voice_training(req: TrainVoiceRequest, request: Request) -> dict[str, Any]:
        """Start an asynchronous RVC v2 or TTS LoRA training job with exclusive GPU swap."""
        _host.check_auth(request)
        _require_enabled()

        engine = req.engine.strip().lower()
        supported_engines = ("rvc-v2", "cosyvoice-lora", "f5-lora", "qwen-sft")
        if engine not in supported_engines:
            raise HTTPException(
                400,
                f"Unsupported training engine {req.engine!r}; supported: {list(supported_engines)}",
            )

        target_voice_ids: list[str] = []
        if req.voice_ids:
            target_voice_ids = [v.strip() for v in req.voice_ids if v and v.strip()]
        elif req.voice_id and req.voice_id.strip():
            target_voice_ids = [req.voice_id.strip()]
        if not target_voice_ids:
            raise HTTPException(400, "voice_id or voice_ids is required")

        primary_voice_id = target_voice_ids[0]
        primary_vdir = _voice_dir(primary_voice_id)
        voices_root = _voices_root()

        if engine == "rvc-v2":
            wav_paths: list[Path] = []
            for vid in target_voice_ids:
                wav_paths.extend(_collect_voice_train_wavs(_voice_dir(vid), req.input_files))
            container_wavs = [f"/voices/{p.relative_to(voices_root).as_posix()}" for p in wav_paths]
            container_out = f"/voices/{primary_vdir.relative_to(voices_root).as_posix()}/rvc"
            gpu_alias = "audio:rvc-train"
            image = RVC_IMAGE
            label = "GPU audio trainer (rvc-v2)"
            train_payload: dict[str, Any] = {
                "voice_id": primary_voice_id,
                "input_wavs": container_wavs,
                "output_dir": container_out,
                "sample_rate": req.sample_rate,
                "f0_method": req.f0_method,
                "epochs": req.epochs,
                "batch_size": req.batch_size,
            }
        else:
            samples: list[dict[str, str]] = []
            for vid in target_voice_ids:
                vdir = _voice_dir(vid)
                meta_path = vdir / "meta.json"
                ref_text = ""
                if meta_path.is_file():
                    try:
                        vmeta = json.loads(meta_path.read_text(encoding="utf-8"))
                        ref_text = str(vmeta.get("ref_text") or "").strip()
                    except (OSError, json.JSONDecodeError):
                        ref_text = ""
                if not ref_text:
                    raise HTTPException(
                        400,
                        f"Voice {vid!r} has no ref_text in meta.json; ref_text is required for TTS LoRA training",
                    )
                for p in _collect_voice_train_wavs(vdir, req.input_files):
                    samples.append(
                        {
                            "wav_path": f"/voices/{p.relative_to(voices_root).as_posix()}",
                            "ref_text": ref_text,
                        }
                    )

            if engine == "cosyvoice-lora":
                out_sub = "cosyvoice"
                gpu_alias = "audio:cosyvoice"
                image = COSYVOICE_IMAGE
                label = "GPU audio trainer (cosyvoice-lora)"
            elif engine == "f5-lora":
                out_sub = "f5-tts"
                gpu_alias = "audio:f5-tts"
                image = F5_TTS_IMAGE
                label = "GPU audio trainer (f5-lora)"
            else:
                out_sub = "qwen-tts"
                gpu_alias = "audio:qwen-tts"
                image = QWEN_TTS_GPU_IMAGE
                label = "GPU audio trainer (qwen-sft)"

            container_out = f"/voices/{primary_vdir.relative_to(voices_root).as_posix()}/{out_sub}"
            train_payload = {
                "voice_id": primary_voice_id,
                "samples": samples,
                "epochs": req.epochs,
                "learning_rate": req.learning_rate,
                "output_dir": container_out,
            }

        async def _start_gpu() -> None:
            global _gpu_audio_container_active
            await _start_audio_container(
                AUDIO_GPU_CONTAINER,
                image,
                gpu=True,
                label=label,
                extra_mounts=[f"{voices_root}:/voices:rw,z"],
            )
            _gpu_audio_container_active = True

        if _has_active_train_job():
            raise HTTPException(
                409,
                "A voice training job is already active on the GPU; wait for it to finish or cancel it first",
            )

        await _host.acquire_audio_gpu(gpu_alias, _start_gpu)
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
            ) as client:
                r = await client.post(
                    f"http://{AUDIO_GPU_CONTAINER}:{AUDIO_PORT}/train",
                    json=train_payload,
                )
            if r.status_code >= 400:
                raise HTTPException(r.status_code, r.text[:300])
            data = _map_train_paths(r.json())
            _touch_gpu_idle()
            job_id = data["job_id"]
            meta: dict[str, Any] = {
                "voice_id": primary_voice_id,
                "engine": engine,
                "container": AUDIO_GPU_CONTAINER,
                "gpu_released": False,
                "watcher": None,
            }
            _train_jobs[job_id] = meta
            meta["watcher"] = asyncio.create_task(_watch_train_job(job_id, meta))
            return data
        except HTTPException:
            await _host.release_engine()
            raise
        except httpx.HTTPError as exc:
            await _host.release_engine()
            raise HTTPException(503, f"Audio trainer unreachable: {exc}") from exc
        except Exception:
            await _host.release_engine()
            raise

    @router.get("/train/{job_id}")
    async def get_voice_training_status(job_id: str, request: Request) -> dict[str, Any]:
        """Poll status and progress metrics for a voice training job."""
        _host.check_auth(request)
        _require_enabled()

        if job_id not in _train_jobs:
            raise HTTPException(404, f"Training job not found: {job_id}")

        container = str(_train_jobs[job_id].get("container") or AUDIO_GPU_CONTAINER)
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
            ) as client:
                r = await client.get(f"http://{container}:{AUDIO_PORT}/train/{job_id}")
        except httpx.HTTPError as exc:
            await _release_train_gpu(job_id)
            raise HTTPException(503, f"Audio trainer unreachable: {exc}") from exc

        if r.status_code == 404:
            await _release_train_gpu(job_id)
            raise HTTPException(404, f"Training job not found: {job_id}")
        if r.status_code >= 400:
            raise HTTPException(r.status_code, r.text[:300])

        data = _map_train_paths(r.json())
        _touch_gpu_idle()
        if data.get("status") in ("completed", "failed", "cancelled"):
            await _release_train_gpu(job_id)
        return data

    @router.delete("/train/{job_id}")
    async def cancel_voice_training(job_id: str, request: Request) -> dict[str, Any]:
        """Cancel a running or queued voice training job and release GPU."""
        _host.check_auth(request)
        _require_enabled()

        if job_id not in _train_jobs:
            raise HTTPException(404, f"Training job not found: {job_id}")

        container = str(_train_jobs[job_id].get("container") or AUDIO_GPU_CONTAINER)
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(AUDIO_REQUEST_TIMEOUT_S, connect=10.0)
            ) as client:
                r = await client.delete(f"http://{container}:{AUDIO_PORT}/train/{job_id}")
        except httpx.HTTPError as exc:
            await _release_train_gpu(job_id)
            raise HTTPException(503, f"Audio trainer unreachable: {exc}") from exc

        await _release_train_gpu(job_id)
        if r.status_code == 404:
            raise HTTPException(404, f"Training job not found: {job_id}")
        if r.status_code >= 400:
            raise HTTPException(r.status_code, r.text[:300])
        return _map_train_paths(r.json())

    return router
