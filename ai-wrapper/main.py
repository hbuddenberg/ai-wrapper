"""VRAM Director: single OpenAI-compatible endpoint for the NUC appliance.

Discovers models from per-folder config.toml files, launches the matching
inference engine container through the host Podman socket, and enforces
strict VRAM isolation (only one engine runs at a time).
"""

import asyncio
import base64
import hashlib
import ipaddress
import socket
import collections
import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import sys
from urllib.parse import urljoin, urlsplit
import tempfile
import time
import tomllib
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ai-wrapper")

PODMAN_URL = os.getenv("PODMAN_URL", "unix:///run/podman/podman.sock")
MODELS_DIR = Path(os.getenv("MODELS_DIR", "/models"))
MODELS_HOST_DIR = os.getenv("MODELS_HOST_DIR", "")
ENGINE_NETWORK = os.getenv("ENGINE_NETWORK", "nuc-infra_ai-isolated-net")
GH_USER = os.getenv("GH_USER", "")
import acp_proxy  # noqa: E402
import audio  # noqa: E402
import catalog  # noqa: E402
import ctxlimits  # noqa: E402
import taxonomy  # noqa: E402

API_KEY = os.getenv("WRAPPER_API_KEY", "")
ALLOW_ANONYMOUS = os.getenv("ALLOW_ANONYMOUS", "").lower() == "true"
# Multi-key store: the env API_KEY (bootstrap, not revocable via API) plus any
# persisted keys in KEYS_FILE (minted via POST /admin/keys, individually revocable).
KEYS_FILE = Path(os.getenv("KEYS_FILE", "/app/api_keys.txt"))
CLI_PROVIDERS_FILE = Path(os.getenv("CLI_PROVIDERS_FILE", str(Path(__file__).parent / "cli_providers.toml")))
API_PROVIDERS_FILE = Path(os.getenv("API_PROVIDERS_FILE", str(Path(__file__).parent / "api_providers.toml")))
CLI_PROMPT_ARG_LIMIT = 4000
CLI_DEFAULT_TIMEOUT_S = 300.0


def _load_keys() -> set:
    """Valid bearer keys = the env API_KEY + any persisted in KEYS_FILE."""
    keys = set()
    if API_KEY:
        keys.add(API_KEY)
    try:
        if KEYS_FILE.exists():
            for line in KEYS_FILE.read_text().splitlines():
                k = line.strip()
                if k and not k.startswith("#"):
                    keys.add(k)
    except OSError as exc:
        log.error("Could not read KEYS_FILE %s: %s", KEYS_FILE, exc)
    return keys
ENGINE_CONTAINER = "llama-engine"
ENGINE_PORT = 8080


def _parse_podman_timeout(name: str, default: float) -> float:
    """Parse a positive-float timeout env var; fall back to `default` (with a
    warning) on missing/invalid/non-positive input. Warn (but still use the
    value) when it is <=10s, close to `stop -t 10`'s own grace period."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError:
        log.warning("%s=%r is not a valid number; using default %ss", name, raw, default)
        return default
    if val <= 0:
        log.warning("%s=%r must be positive; using default %ss", name, raw, default)
        return default
    if val <= 10:
        log.warning(
            "%s=%s is very low (<=10s), close to the `stop -t 10` grace period", name, val)
    return val


PODMAN_TIMEOUT_S = _parse_podman_timeout("PODMAN_TIMEOUT_S", 30.0)
PODMAN_RUN_TIMEOUT_S = _parse_podman_timeout("PODMAN_RUN_TIMEOUT_S", 300.0)
PODMAN_PULL_TIMEOUT_S = _parse_podman_timeout("PODMAN_PULL_TIMEOUT_S", 120.0)
ENGINE_PULL = os.getenv("ENGINE_PULL", "1").strip().lower() not in ("0", "false", "no", "off")

def _parse_engine_ports(env: str) -> dict:
    # Per-engine published host port. Engines are mutually exclusive on the GPU,
    # so only the active engine's port is live at a time. Override via ENGINE_PORTS.
    out = {"llama-cuda": 5121, "llama-atomic": 5122, "llama-tom": 5123,
           "llama-betelgeuse": 5124, "llama-ingx": 5125,
           "llama-rstrata": 5126, "llama-strata": 5127,
           "llama-fermion": 5129}  # 5128 is the wrapper itself
    for item in (env or "").split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = int(v.strip())
    return out
ENGINE_PORTS = _parse_engine_ports(os.getenv("ENGINE_PORTS", ""))
VRAM_COOLDOWN_S = 1.5
DEFAULT_LOAD_TIMEOUT_S = 30

WRAPPER_MODE = os.getenv("WRAPPER_MODE", "dynamic").lower()
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "")


def _parse_default_max_tokens(name: str, default: int) -> int:
    """Parse a non-negative-int env var; fall back to `default` (with a
    warning) on missing/invalid/negative input. 0 is a valid value (disables
    injection) and is NOT treated as invalid."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError:
        log.warning("%s=%r is not a valid integer; using default %s", name, raw, default)
        return default
    if val < 0:
        log.warning("%s=%r must be non-negative; using default %s", name, raw, default)
        return default
    return val


DEFAULT_MAX_TOKENS = _parse_default_max_tokens("DEFAULT_MAX_TOKENS", 4096)

# Fix 2: allowlist for [args] keys
_ARGS_ALLOWLIST = {"ctx_size", "n_gpu_layers", "flash_attn", "draft_model",
                   "draft_max", "draft_min", "load_timeout", "mmproj", "extra",
                   "default_max_tokens", "supports_reasoning",
                   "supports_reasoning_effort", "supports_tools",
                   "max_concurrency", "max_queue",
                   "reasoning_effort_passthrough", "stop"}
# Regex for extra items: --flag[=value] or bare value
_EXTRA_FLAG_RE = re.compile(r'^--[A-Za-z0-9][A-Za-z0-9_.:=-]*$')
_EXTRA_BARE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:=-]*$')
# Model-relative container path (e.g. extra GGUF shards passed via --ple)
_EXTRA_MODEL_PATH_RE = re.compile(r'^/models/[A-Za-z0-9][A-Za-z0-9._/-]*$')
# Tensor override pattern value (e.g. -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU')
_EXTRA_TENSOR_PATTERN_RE = re.compile(r'^[A-Za-z0-9_.\\=,()|\-]+$')


def _is_safe_extra_value(item: str) -> bool:
    """Bare identifier, a safe /models/ path, a tensor override pattern, or a JSON literal.

    Values are shlex-quoted downstream, so JSON braces/quotes are injection-safe;
    validation exists to keep accidental garbage out of the engine command line.
    """
    if _EXTRA_BARE_RE.match(item):
        return True
    if item.startswith("/"):
        return bool(_EXTRA_MODEL_PATH_RE.match(item)) and ".." not in item
    if _EXTRA_TENSOR_PATTERN_RE.match(item):
        return True
    try:
        parsed = json.loads(item)
    except (ValueError, TypeError):
        return False
    # A JSON string literal could smuggle a flag ("--evil") — only structured values allowed.
    return not isinstance(parsed, str)
# Regex for valid alias/folder names
_ALIAS_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')

active_alias: str | None = None

# Engine guard: one Condition protects active_alias transitions, the in-flight
# request count and the single-swapper flag. Swap I/O runs OUTSIDE the guard
# so in-flight requests can drain while the swapper waits.
_guard = asyncio.Condition()
_inflight: int = 0
_swapping: bool = False

_registry: dict[str, dict] = {}
# Fix 3: per-file mtime signature instead of directory mtime
_registry_sig: dict[str, float] = {}
_schema_cache: dict[str, set[str]] = {}
_cli_registry: dict[str, dict] = {}
_cli_registry_mtime: float | None = None
_cli_registry_catalog_version: int = -1
_catalog_state = catalog.CatalogState()
_cli_redirects: dict[str, str] = {}
CATALOG_REFRESH_S = float(os.getenv("CATALOG_REFRESH_HOURS", "6")) * 3600
MAINTENANCE_INTERVAL_S = float(os.getenv("MAINTENANCE_INTERVAL_S", "600"))
_cli_semaphores: dict[str, asyncio.Semaphore] = {}

_model_slot_sems: dict[str, asyncio.Semaphore] = {}
_model_waiting: dict[str, int] = {}


def _model_queue_limits(args: dict) -> tuple[int, int]:
    try:
        max_conc = int(args.get("max_concurrency", 1))
    except (TypeError, ValueError):
        max_conc = 1
    try:
        max_queue = int(args.get("max_queue", 8))
    except (TypeError, ValueError):
        max_queue = 8
    return max(1, max_conc), max(0, max_queue)


async def acquire_model_slot(alias: str, args: dict) -> None:
    """Bound concurrent requests per model (FIFO queue) to protect VRAM/RAM."""
    sem = _model_slot_sems.get(alias)
    _, max_queue = _model_queue_limits(args)
    if sem is None:
        max_conc, _ = _model_queue_limits(args)
        sem = asyncio.Semaphore(max_conc)
        _model_slot_sems[alias] = sem
    if not sem.locked():
        await sem.acquire()
        return
    waiting = _model_waiting.get(alias, 0)
    if waiting >= max_queue:
        raise HTTPException(429, f"Request queue full for {alias!r} (max_queue={max_queue})")
    _model_waiting[alias] = waiting + 1
    try:
        await sem.acquire()
    finally:
        _model_waiting[alias] = max(0, _model_waiting.get(alias, 1) - 1)


def release_model_slot(alias: str) -> None:
    sem = _model_slot_sems.get(alias)
    if sem is not None:
        sem.release()


def scan_cli_registry() -> dict[str, dict]:
    """Load CLI-backed proxy models from CLI_PROVIDERS_FILE with mtime caching."""
    global _cli_registry, _cli_registry_mtime, _cli_registry_catalog_version, _cli_redirects
    try:
        mtime = CLI_PROVIDERS_FILE.stat().st_mtime
    except FileNotFoundError:
        _cli_registry = {}
        _cli_registry_mtime = None
        return {}

    if _cli_registry_mtime == mtime and _cli_registry_catalog_version == _catalog_state.version:
        return _cli_registry

    try:
        with CLI_PROVIDERS_FILE.open("rb") as f:
            cfg = tomllib.load(f)
    except Exception as exc:
        log.error("Failed to load CLI providers from %s: %s", CLI_PROVIDERS_FILE, exc)
        return _cli_registry

    providers = cfg.get("providers", {})
    parsed: dict[str, dict] = {}
    for provider_name, pdata in providers.items():
        if not isinstance(pdata, dict):
            continue
        binary = str(pdata.get("binary") or provider_name)
        fallback_binary = str(pdata.get("fallback_binary") or provider_name)
        max_conc = max(1, int(pdata.get("max_concurrency", 2)))
        timeout_s = float(pdata.get("timeout_s", CLI_DEFAULT_TIMEOUT_S))
        provider_ctx = int(pdata.get("default_context_length") or 128000)
        provider_out = int(pdata.get("default_max_output_tokens") or 8192)
        models = pdata.get("models", {})
        if not isinstance(models, dict):
            continue
        for model_id, mdata in models.items():
            ctx_len = int(mdata.get("context_length", provider_ctx)) if isinstance(mdata, dict) else provider_ctx
            max_out = int(mdata.get("max_output_tokens", provider_out)) if isinstance(mdata, dict) else provider_out
            default_eff = mdata.get("default_effort") if isinstance(mdata, dict) else None
            supp_eff = bool(mdata.get("supports_effort", False)) if isinstance(mdata, dict) else False
            sup_reason = bool(mdata.get("supports_reasoning", supp_eff or True)) if isinstance(mdata, dict) else True
            sup_effort = bool(mdata.get("supports_reasoning_effort", supp_eff or True)) if isinstance(mdata, dict) else True
            sup_tools = bool(mdata.get("supports_tools", True)) if isinstance(mdata, dict) else True
            sup_vision = bool(mdata.get("supports_vision", True)) if isinstance(mdata, dict) else True
            parsed[model_id] = {
                "provider": provider_name,
                "binary": binary,
                "fallback_binary": fallback_binary,
                "max_concurrency": max_conc,
                "timeout_s": timeout_s,
                "context_length": ctx_len,
                "max_output_tokens": max_out,
                "default_effort": default_eff,
                "supports_effort": supp_eff,
                "supports_reasoning": sup_reason,
                "supports_reasoning_effort": sup_effort,
                "supports_tools": sup_tools,
                "supports_vision": sup_vision,
                "acp_adapter": pdata.get("acp_adapter"),
                "acp_model": mdata.get("acp_model") if isinstance(mdata, dict) else None,
                "max_prompt_bytes": int((mdata.get("max_prompt_bytes") if isinstance(mdata, dict) else None)
                                        or pdata.get("max_prompt_bytes") or 0) or None,
                "meta": taxonomy.meta_from(mdata, pdata),
            }
    parsed, _cli_redirects = catalog.apply(parsed, providers, _catalog_state)
    for _entry in parsed.values():  # recomputed after the live catalog: discovered models get their own window's budget
        _entry["prompt_budget_bytes"] = ctxlimits.prompt_budget_bytes(
            _entry["context_length"], _entry.get("max_output_tokens", 8192), _entry.get("max_prompt_bytes"))
    _cli_registry = parsed
    _cli_registry_mtime = mtime
    _cli_registry_catalog_version = _catalog_state.version
    _cli_semaphores.clear()
    return _cli_registry


_api_registry: dict[str, dict] = {}
_api_registry_mtime: float | None = None
_api_registry_limits_version = -1
# Real windows learned from each provider's own /v1/models: {provider: {model_id: {context_length, max_output_tokens}}}
_api_limits: dict[str, dict[str, dict[str, int]]] = {}
_api_limits_version = 0
_api_limits_attempted: float | None = None
API_LIMITS_REFRESH_S = float(os.getenv("API_LIMITS_REFRESH_HOURS", "6")) * 3600
_api_semaphores: dict[str, asyncio.Semaphore] = {}


def scan_api_registry() -> dict[str, dict]:
    """Load API-backed (OpenAI-compatible upstream) models from API_PROVIDERS_FILE with mtime caching."""
    global _api_registry, _api_registry_mtime, _api_registry_limits_version
    try:
        mtime = API_PROVIDERS_FILE.stat().st_mtime
    except FileNotFoundError:
        _api_registry = {}
        _api_registry_mtime = None
        return {}

    if _api_registry_mtime == mtime and _api_registry_limits_version == _api_limits_version:
        return _api_registry

    try:
        with API_PROVIDERS_FILE.open("rb") as f:
            cfg = tomllib.load(f)
    except Exception as exc:
        log.error("Failed to load API providers from %s: %s", API_PROVIDERS_FILE, exc)
        return _api_registry

    providers = cfg.get("providers", {})
    parsed: dict[str, dict] = {}
    ids: dict[str, int] = {}
    for provider_name, pdata in providers.items():
        if not isinstance(pdata, dict):
            continue
        base_url = str(pdata.get("base_url") or "").rstrip("/")
        api_key = str(pdata.get("api_key") or "")
        if not base_url.startswith(("http://", "https://")) or not api_key:
            log.error("API provider %r: base_url/api_key missing or invalid — excluded", provider_name)
            continue
        max_conc = max(1, int(pdata.get("max_concurrency", 2)))
        timeout_s = float(pdata.get("timeout_s", CLI_DEFAULT_TIMEOUT_S))
        models = pdata.get("models", {})
        if not isinstance(models, dict):
            continue
        for model_id, mdata in models.items():
            if not isinstance(mdata, dict):
                continue
            # A fully-nested table (e.g. an unquoted dotted id like glm-5.3-flash
            # written as a bare table header) is a config mistake, not a model.
            if mdata and all(isinstance(v, dict) for v in mdata.values()):
                log.error("API provider %s: model id %r looks like a nested table (quote dotted ids) — excluded",
                          provider_name, model_id)
                continue
            if not _ALIAS_RE.match(str(model_id)):
                log.error("API provider %s: model id %r is not a safe identifier — excluded",
                          provider_name, model_id)
                continue
            ids[model_id] = ids.get(model_id, 0) + 1
            m = mdata if isinstance(mdata, dict) else {}
            upstream = _api_limits.get(provider_name, {}).get(model_id, {})
            parsed[model_id] = {
                "provider": provider_name,
                "base_url": base_url,
                "api_key": api_key,
                "max_concurrency": max_conc,
                "timeout_s": timeout_s,
                # explicit config wins; else what the upstream itself reports; else a conservative default
                "context_length": int(m.get("context_length") or upstream.get("context_length") or 200000),
                "max_output_tokens": int(m.get("max_output_tokens") or upstream.get("max_output_tokens") or 8192),
                "context_source": ("config" if m.get("context_length")
                                   else "upstream" if upstream.get("context_length") else "default"),
                "supports_reasoning": bool(m.get("supports_reasoning", True)),
                "supports_reasoning_effort": bool(m.get("supports_reasoning_effort", False)),
                "supports_tools": bool(m.get("supports_tools", True)),
                "supports_vision": bool(m.get("supports_vision", False)),
                "meta": taxonomy.meta_from(m, pdata),
            }
    # Exclude ids duplicated across providers (same rule as the GGUF registry)
    for model_id in [mid for mid, n in ids.items() if n > 1]:
        log.error("Duplicate API model id %r across providers — ALL excluded", model_id)
        parsed.pop(model_id, None)

    _api_registry = parsed
    _api_registry_mtime = mtime
    _api_registry_limits_version = _api_limits_version
    _api_semaphores.clear()
    return _api_registry


def _get_api_semaphore(provider: str, max_concurrency: int) -> asyncio.Semaphore:
    sem = _api_semaphores.get(provider)
    if sem is None:
        sem = asyncio.Semaphore(max_concurrency)
        _api_semaphores[provider] = sem
    return sem


def _get_cli_semaphore(provider: str, max_concurrency: int) -> asyncio.Semaphore:
    sem = _cli_semaphores.get(provider)
    if sem is None:
        sem = asyncio.Semaphore(max(1, max_concurrency))
        _cli_semaphores[provider] = sem
    return sem


def _resolve_cli_binary(entry: dict) -> str:
    """Resolve CLI binary from configured path or PATH."""
    for candidate in (entry.get("binary", ""), entry.get("fallback_binary", ""), entry.get("provider", "")):
        if not candidate:
            continue
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    raise HTTPException(
        503,
        f"CLI binary for provider {entry.get('provider')!r} not found "
        f"(checked {entry.get('binary')!r} and PATH)",
    )


def _validate_args(args: dict, cfg_path: Path | str, schema_flags: set[str] | None = None) -> bool:
    """Return True if [args] is valid; log and return False otherwise."""
    unknown = set(args) - _ARGS_ALLOWLIST
    if unknown:
        log.error("Config %s: unknown [args] keys %s — excluded from registry", cfg_path, unknown)
        return False
    stop = args.get("stop")
    if stop is not None and not (
        isinstance(stop, list) and all(isinstance(s, str) and s for s in stop)
    ):
        log.error("Config %s: [args].stop must be a list of non-empty strings — excluded", cfg_path)
        return False
    extra = args.get("extra")
    if extra is not None:
        if not isinstance(extra, list):
            log.error("Config %s: [args].extra must be a list of strings — excluded", cfg_path)
            return False
        for item in extra:
            if not isinstance(item, str):
                log.error("Config %s: [args].extra items must be strings — excluded", cfg_path)
                return False
            if item.startswith("-"):
                if not _EXTRA_FLAG_RE.match(item):
                    log.error("Config %s: [args].extra item %r is not a safe flag — excluded",
                              cfg_path, item)
                    return False
                if schema_flags is not None:
                    flag_name = item.split("=", 1)[0]
                    if flag_name not in schema_flags:
                        log.error("Config %s: flag %r is not supported by engine schema", cfg_path, flag_name)
                        return False
            elif not _is_safe_extra_value(item):
                log.error("Config %s: [args].extra item %r is not a safe value — excluded",
                          cfg_path, item)
                return False
    draft = args.get("draft_model")
    if draft is not None and ("/" in draft or ".." in draft):
        log.error("Config %s: [args].draft_model %r must be a filename, not a path — excluded",
                  cfg_path, draft)
        return False
    for qkey in ("max_concurrency", "max_queue"):
        qval = args.get(qkey)
        if qval is not None:
            if isinstance(qval, bool) or not isinstance(qval, int) or qval < 0:
                log.error(
                    "Config %s: [args].%s %r must be a non-negative integer — excluded",
                    cfg_path, qkey, qval)
                return False
    default_max_tokens = args.get("default_max_tokens")
    if default_max_tokens is not None:
        # isinstance(True, int) is True in Python, so bool must be excluded
        # explicitly or `default_max_tokens = true` would silently pass as 1.
        if isinstance(default_max_tokens, bool) or not isinstance(default_max_tokens, int) \
                or default_max_tokens < 0:
            log.error(
                "Config %s: [args].default_max_tokens %r must be a non-negative integer — excluded",
                cfg_path, default_max_tokens)
            return False
    return True


async def get_engine_schema(engine: str) -> set[str] | None:
    """Lazily load and digest-cache the engine's flags.toml schema using CPU-only podman inspection."""
    image = f"ghcr.io/{GH_USER}/{engine}:latest"
    try:
        inspect_out = await podman("image", "inspect", "--format", "{{.Digest}}", image,
                                    check=False, timeout=PODMAN_TIMEOUT_S)
        digest = inspect_out.strip()
        if not digest or "sha256:" not in digest:
            digest = image
    except Exception as exc:
        log.warning("Could not inspect image digest for %s: %s", engine, exc)
        digest = image

    if digest in _schema_cache:
        return _schema_cache[digest]

    try:
        # Explicit SHORT bound: this call is "podman run" but a metadata read
        # (cat a file inside the image), not an image pull — it happens on
        # EVERY acquire_engine(), so it must not inherit the long
        # PODMAN_RUN_TIMEOUT_S that _podman_exec auto-selects for "run".
        out = await podman(
            "run", "--rm", "--entrypoint", "/bin/cat", image, "/etc/llama-engine/flags.toml",
            check=False, timeout=PODMAN_TIMEOUT_S
        )
        if not out.strip() or "flags" not in out:
            log.warning("No valid flags.toml found for engine %s (digest %s); falling back to legacy allowlist", engine, digest)
            return None
        cfg = tomllib.loads(out)
        flags_list = cfg.get("flags", {}).get("flags", [])
        if isinstance(flags_list, list):
            flag_set = set(flags_list)
            _schema_cache[digest] = flag_set
            return flag_set
    except Exception as exc:
        log.warning("Failed to load schema for engine %s (digest %s): %s; falling back to legacy allowlist", engine, digest, exc)

    return None


def scan_registry() -> dict[str, dict]:
    """Scan MODELS_DIR for <folder>/config.toml files and build the registry."""
    global _registry, _registry_sig

    # Fix 3: build a per-file signature and compare
    cfg_paths = sorted(MODELS_DIR.glob("*/config.toml"))
    try:
        sig = {str(p): p.stat().st_mtime for p in cfg_paths}
    except FileNotFoundError:
        return {}

    if sig == _registry_sig:
        return _registry

    counts: dict[str, int] = {}
    candidates: list[tuple[str, dict]] = []

    for cfg_path in cfg_paths:
        try:
            with cfg_path.open("rb") as f:
                cfg = tomllib.load(f)
            model = cfg["model"]
            alias = model["alias"]
            folder = cfg_path.parent.name

            # Fix 2: validate alias format
            if not _ALIAS_RE.match(alias):
                log.error("Config %s: alias %r is not a safe identifier — excluded", cfg_path, alias)
                continue

            # Fix 2: validate folder name (no path separators)
            if "/" in folder or "\\" in folder or ".." in folder:
                log.error("Config %s: folder name %r contains path separators — excluded",
                          cfg_path, folder)
                continue

            # Fix 2: validate file field
            file_val = model.get("file", "model.gguf")
            if "/" in file_val or ".." in file_val:
                log.error("Config %s: model.file %r must be a filename, not a path — excluded",
                          cfg_path, file_val)
                continue

            if not (cfg_path.parent / file_val).is_file():
                log.warning("Config %s: model.file %r not found on disk — excluded",
                            cfg_path, file_val)
                continue

            args = cfg.get("args", {})
            if not _validate_args(args, cfg_path):
                continue

            counts[alias] = counts.get(alias, 0) + 1
            candidates.append((alias, {
                "alias": alias,
                "engine": model["engine"],
                "folder": folder,
                "file": file_val,
                "args": args,
                "meta": taxonomy.meta_from(model),
            }))
        except Exception as exc:
            log.warning("Invalid config %s: %s", cfg_path, exc)

    # Fix 4: exclude ALL entries with a duplicate alias
    registry: dict[str, dict] = {}
    for alias, entry in candidates:
        if counts[alias] > 1:
            log.error("Duplicate alias %r found in multiple configs — ALL excluded", alias)
            continue
        registry[alias] = entry

    _registry, _registry_sig = registry, sig
    log.info("Model registry: %s", list(registry))
    return registry


_WRAPPER_ONLY_ARGS = {
    "load_timeout", "default_max_tokens",
    "supports_reasoning", "supports_reasoning_effort", "supports_tools",
    "max_concurrency", "max_queue", "reasoning_effort_passthrough",
    "stop",  # per-model stop sequences, merged into each chat request
}  # accepted in config.toml, never a llama-server flag


# Engines whose launch/CLI dialect differs from llama-server. The mappings mirror
# llama_switch_render.py (the host-side launcher) so both paths stay consistent.
ENGINE_STRATA = "llama-strata"
ENGINE_RSTRATA = "llama-rstrata"
ENGINE_FERMION = "llama-fermion"  # proprietary Fermion runtime serving Neutrino-2 (weights: Fermion Community License 1.1)
# Engines that reject unauthenticated calls. The start_engine load loop's /health probe stays
# unauthenticated: the Fermion runtime answered /health without a key in the spike.
AUTH_ENGINES = {ENGINE_STRATA, ENGINE_RSTRATA, ENGINE_FERMION}
ENGINE_CACHE_HOST_DIR = os.getenv("ENGINE_CACHE_HOST_DIR", "")  # host path; required for strata/rstrata/fermion volumes
# Per-launch key the wrapper hands to AUTH_ENGINES (the engine's published host port
# bypasses the wrapper). Random, never the client key; set by start_engine, cleared by stop_engine.
_engine_key = ""
_STRATA_SET_WORD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*=\S*")


def build_engine_command(entry: dict, engine_key: str = "") -> list[str]:
    """Translate a config.toml [args] table into the engine's launch command.

    `engine_key` is the per-launch engine key (rstrata --api-key); empty = none."""
    folder = f"/models/{entry['folder']}"
    # Guard by construction: every branch below reads the filtered dict, so a
    # future `if "default_max_tokens" in args:` branch is dead by construction.
    args = {k: v for k, v in entry["args"].items() if k not in _WRAPPER_ONLY_ARGS}
    if entry["engine"] == ENGINE_STRATA:
        # The upstream entrypoint reads env vars (see _engine_env_args); the
        # container command is just its default subcommand.
        if "mmproj" in args:
            log.warning("Engine %s has no mmproj support; dropping mmproj for %s",
                        entry["engine"], entry["alias"])
        return ["run"]
    if entry["engine"] == ENGINE_FERMION:
        # Weights are resolved by alias from FERMION_MODEL_DIR (see _engine_env_args);
        # a directory --model would mean a TRTC container, so the alias is positional.
        cmd = ["fermion", "serve", "neutrino-2",
               "--host", "0.0.0.0", "--port", str(ENGINE_PORT)]
        if "ctx_size" in args:
            cmd += ["--ctx", str(args["ctx_size"])]
        cmd += ["--served-model-name", entry["alias"]]
        if "mmproj" in args:
            log.warning("Engine %s has no mmproj support; dropping mmproj for %s",
                        entry["engine"], entry["alias"])
        if engine_key:
            cmd += ["--api-key", engine_key]
        cmd += [str(x) for x in args.get("extra", [])]
        return cmd
    if entry["engine"] == ENGINE_RSTRATA:
        cmd = ["rustingstrata", "serve", "--gpu", "--backend", "cuda",
               "--model", f"{folder}/{entry['file']}",
               "--addr", f"0.0.0.0:{ENGINE_PORT}", "--alias", entry["alias"]]
        if "ctx_size" in args:
            cmd += ["--ctx", str(args["ctx_size"])]
        if "mmproj" in args:
            log.warning("Engine %s has no mmproj support; dropping mmproj for %s",
                        entry["engine"], entry["alias"])
        if engine_key:
            cmd += ["--api-key", engine_key]
        cmd += [str(x) for x in args.get("extra", [])]
        return cmd
    cmd = ["llama-server", "-m", f"{folder}/{entry['file']}",
           "--host", "0.0.0.0", "--port", str(ENGINE_PORT)]
    if "ctx_size" in args:
        cmd += ["-c", str(args["ctx_size"])]
    if "n_gpu_layers" in args:
        cmd += ["-ngl", str(args["n_gpu_layers"])]
    if args.get("flash_attn"):
        # These llama.cpp forks take --flash-attn [on|off|auto], not a bare flag.
        cmd += ["--flash-attn", "on"]
    if "draft_model" in args:
        cmd += ["--model-draft", f"{folder}/{args['draft_model']}"]
    if "draft_max" in args:
        cmd += ["--draft-max", str(args["draft_max"])]
    if "draft_min" in args:
        cmd += ["--draft-min", str(args["draft_min"])]
    if "mmproj" in args:
        mm_val = str(args["mmproj"])
        mm_path = mm_val if mm_val.startswith("/") else f"{folder}/{mm_val}"
        cmd += ["--mmproj", mm_path]
    cmd += [str(x) for x in args.get("extra", [])]
    return cmd


def _engine_volume_args(engine: str) -> list[str]:
    """Writable cache/data volumes the non-llama-server engines need (host paths).

    ENGINE_CACHE_HOST_DIR must point at a host directory (the wrapper talks to the
    host podman socket): unset means no volume, which leaves strata without /data
    (its prepared files are lost) and rstrata without /cache (kernels recompiled).
    """
    target = {ENGINE_RSTRATA: "/cache", ENGINE_STRATA: "/data", ENGINE_FERMION: "/data"}.get(engine)
    if not target:
        return []
    if not ENGINE_CACHE_HOST_DIR:
        log.warning("ENGINE_CACHE_HOST_DIR unset: no %s volume for %s", target, engine)
        return []
    host_dir = f"{ENGINE_CACHE_HOST_DIR}/{engine}"
    try:
        # the wrapper container mounts ENGINE_CACHE_HOST_DIR at the same path (compose)
        os.makedirs(host_dir, exist_ok=True)
    except OSError as exc:
        log.warning("Cannot create engine cache dir %s (%s); podman will report it if missing",
                    host_dir, exc)
    return ["-v", f"{host_dir}:{target}:z"]


def _strata_set_words(entry: dict) -> list[str]:
    """The strata `extra` words (joined into STRATA_SET); the single KEY=VALUE check.
    Raises HTTPException 503 when a word is not KEY=VALUE."""
    extra = [str(x) for x in (entry["args"].get("extra") or [])]
    for word in extra:
        if not _STRATA_SET_WORD.fullmatch(word):
            raise HTTPException(
                503, f"Invalid extra {word!r} for engine {ENGINE_STRATA} (model "
                     f"{entry['alias']!r}): STRATA_SET words must be KEY=VALUE without a leading '--'")
    return extra


def _validate_engine_entry(entry: dict) -> None:
    """Reject a bad engine-specific config. start_engine calls it BEFORE stop_engine so
    a bad config.toml never unloads the running engine. Raises HTTPException 503."""
    if entry["engine"] == ENGINE_STRATA:
        _strata_set_words(entry)


def _engine_env_args(entry: dict, engine_key: str = "") -> dict:
    """Environment for the strata entrypoint and the fermion runtime: derived values
    first, [model] env wins (same precedence as llama_switch_render.render). Raises
    HTTPException 503 when a strata `extra` word is not KEY=VALUE (it is joined into
    STRATA_SET)."""
    if entry["engine"] == ENGINE_FERMION:
        env = {
            "FERMION_MODEL_DIR": f"/models/{entry['folder']}",
            "HF_HUB_OFFLINE": "1",
            "FERMION_NO_UPDATE_CHECK": "1",
        }
        env.update({str(k): str(v) for k, v in (entry.get("env") or {}).items()})
        return env
    if entry["engine"] != ENGINE_STRATA:
        return {}
    args = entry["args"]
    env = {
        "MODEL_PATH": f"/models/{entry['folder']}/{entry['file']}",
        "CONTEXT": str(args.get("ctx_size", 65536)),
        "PORT": str(ENGINE_PORT),
    }
    extra = _strata_set_words(entry)
    if extra:
        env["STRATA_SET"] = " ".join(extra)
    if engine_key:
        env["API_KEY"] = engine_key
    else:
        log.warning("No engine key: strata refuses non-loopback serving "
                    "without a key; engine %s will not be reachable", entry["alias"])
    env.update({str(k): str(v) for k, v in (entry.get("env") or {}).items()})
    return env


def _engine_auth_headers(engine: str | None) -> dict:
    """Bearer auth with the per-launch engine key; llama-server family is open."""
    if engine in AUTH_ENGINES and _engine_key:
        return {"Authorization": f"Bearer {_engine_key}"}
    return {}


def _active_engine_name() -> str | None:
    entry = (_registry or {}).get(active_alias or "")
    return entry["engine"] if entry else None


class PodmanTimeout(RuntimeError):
    """A podman subprocess exceeded its bound. Always raised, never conflated
    with a clean non-zero exit (check=False does not suppress this)."""


async def _podman_exec(*args: str, timeout: float | None = None) -> tuple[int, str, str]:
    """Bounded podman subprocess execution. Kills and reaps the child on
    expiry or cancellation so a stalled podman CLI/socket never leaks an
    orphaned process nor blocks the caller forever."""
    if timeout is None:
        timeout = PODMAN_RUN_TIMEOUT_S if args and args[0] == "run" else PODMAN_TIMEOUT_S
    proc = await asyncio.create_subprocess_exec(
        "podman", "--url", PODMAN_URL, *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        await _kill_and_reap(proc)
        raise PodmanTimeout(
            f"podman {' '.join(args[:2])} timed out after {timeout}s")
    except asyncio.CancelledError:
        await _kill_and_reap(proc)
        raise
    return proc.returncode, out.decode(), err.decode()


async def _kill_and_reap(proc) -> None:
    """Kill an orphaned podman child and bound the reap so this never hangs.
    Best-effort: any failure here is logged, never propagated, so the caller's
    PodmanTimeout is always raised instead of being replaced by a cleanup error."""
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    except Exception as exc:
        log.warning("Failed to kill orphaned podman child (pid=%s): %s", getattr(proc, "pid", "?"), exc)
    try:
        await asyncio.wait_for(proc.wait(), 5)
    except asyncio.TimeoutError:
        pass
    except Exception as exc:
        log.warning("Failed to reap orphaned podman child (pid=%s): %s", getattr(proc, "pid", "?"), exc)


async def podman(*args: str, check: bool = True, timeout: float | None = None) -> str:
    rc, out, err = await _podman_exec(*args, timeout=timeout)
    # Fix 6: include both stdout and stderr in the error message
    if check and rc != 0:
        raise RuntimeError(
            f"podman {' '.join(args[:2])} failed "
            f"(rc={rc}): {err.strip()} | stdout: {out.strip()}"
        )
    return out


async def podman_rc(*args: str, timeout: float | None = None) -> int:
    """Like podman() but returns only the exit code (used for exists checks)."""
    rc, _out, _err = await _podman_exec(*args, timeout=timeout)
    return rc


async def stop_engine() -> None:
    global active_alias, _engine_key
    try:
        # Grace period 2s instead of 10s: llama-server is stateless inference,
        # no need to wait 10s for SIGTERM before SIGKILL during model swap.
        await podman("stop", "--ignore", "-t", "2", ENGINE_CONTAINER, check=False)
        await podman("rm", "--ignore", "-f", ENGINE_CONTAINER, check=False)
        # Verify the container is actually gone
        rc = await podman_rc("container", "exists", ENGINE_CONTAINER)
        if rc == 0:
            raise RuntimeError(f"Container {ENGINE_CONTAINER!r} still exists after stop+rm")
        await audio.stop_gpu_container()
    finally:
        # active_alias is cleared on BOTH success and failure (including a
        # PodmanTimeout propagating from any of the calls above): once we no
        # longer trust the engine is cleanly stopped, the wrapper must stop
        # believing the old alias is live so the next request retries the
        # swap rather than short-circuiting to a dead engine forever.
        # active_alias reset here is safe: _swapping=True at all call sites
        # prevents concurrent guard-protected reads. This is the single
        # source of truth for "no engine is loaded" after a stop, including
        # failed swap recovery.
        active_alias = None
        _engine_key = ""


def _env_number(name: str, default: float) -> float:
    """Positive-or-zero float env var (0 disables a guard); invalid -> default."""
    raw = os.getenv(name)
    if raw is None or raw == "":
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


# Memory guards for the rest of the host: an engine must not take the whole machine.
ENGINE_RAM_RESERVE_MB = int(_env_number("ENGINE_RAM_RESERVE_MB", 1024))    # other processes keep this much RAM
ENGINE_VRAM_RESERVE_MB = int(_env_number("ENGINE_VRAM_RESERVE_MB", 128))  # and this much VRAM free
ENGINE_IDLE_UNLOAD_S = _env_number("ENGINE_IDLE_UNLOAD_S", 3600.0)        # unused this long -> free VRAM+RAM
ENGINE_EXIT_CHECK_S = 2.0   # how often the load loop checks the engine is still alive
ENGINE_IDLE_RECHECK_S = 30.0  # an engine idle longer than this is checked before reuse
_engine_idle_since: float | None = None  # loop time the engine went idle (no request)

# Vision sidecar: a small VLM on the CPU describes images for text-only models.
VISION_SIDECAR_ALIAS = os.getenv("VISION_SIDECAR_ALIAS", "vision-sidecar")
VISION_SIDECAR_CONTAINER = "vision-sidecar"
VISION_SIDECAR_LOAD_TIMEOUT_S = float(_env_number("VISION_SIDECAR_LOAD_TIMEOUT_S", 180.0))
VISION_CACHE_SIZE = 64
VISION_DESCRIBE_PROMPT = (
    "Describí esta imagen con detalle para otro modelo de texto que no puede verla. "
    "Transcribí literalmente todo el texto visible. Mencioná colores, números, personas, "
    "objetos, cantidades y cómo están dispuestos.")
_vision_cache: "collections.OrderedDict[str, str]" = collections.OrderedDict()
_vision_sidecar_started = False
_vision_sidecar_last_used: float | None = None
_vision_sidecar_lock = asyncio.Lock()

# Images given as http(s) URLs are downloaded by the wrapper (never by the model).
VISION_URL_MAX_BYTES = int(_env_number("VISION_URL_MAX_BYTES", 10 * 1024 * 1024))
VISION_URL_TIMEOUT_S = 20.0          # per read/connect
VISION_URL_TOTAL_DEADLINE_S = 60.0  # whole download, even with slow drips
VISION_ALLOW_PRIVATE_URLS = os.getenv("VISION_ALLOW_PRIVATE_URLS", "off").lower() in ("1", "on", "true")
# Many CDNs (Wikimedia) reject a missing/python User-Agent with 403.
VISION_USER_AGENT = "ai-wrapper/1.0 (self-hosted vision image fetch)"


def _sidecar_run_args(entry: dict, total_mib: int | None, reserve_mib: int) -> list[str]:
    """podman run args for the sidecar: same image and engine network, CPU only."""
    args = dict(entry.get("args", {}))
    args["n_gpu_layers"] = 0
    args.pop("flash_attn", None)
    cmd = build_engine_command(dict(entry, args=args))
    models_host = MODELS_HOST_DIR or "/models"
    image = f"ghcr.io/{GH_USER}/{entry['engine']}:latest"
    run = ["run", "-d", "--name", VISION_SIDECAR_CONTAINER, "--network", ENGINE_NETWORK,
           # the engine images link libcuda: the stub bundled in the models dir lets the
           # CPU-only sidecar start without the GPU device (CUDA init then fails gracefully)
           "-e", "LD_LIBRARY_PATH=/usr/local/lib:/models/.vision-stubs"]
    if total_mib and reserve_mib > 0 and total_mib > reserve_mib:
        run += ["--memory", f"{total_mib - reserve_mib}m"]
    run += ["-v", f"{models_host}:/models:ro,z", image, *cmd]
    return run


async def _ensure_vision_sidecar() -> None:
    """Start the sidecar container (CPU) on first use; it stays up while used."""
    global _vision_sidecar_started, _vision_sidecar_last_used
    now = asyncio.get_running_loop().time()
    if _vision_sidecar_started:
        _vision_sidecar_last_used = now
        return
    async with _vision_sidecar_lock:
        if _vision_sidecar_started:
            _vision_sidecar_last_used = now
            return
        entry = scan_registry().get(VISION_SIDECAR_ALIAS)
        if not entry:
            raise HTTPException(
                503, f"No vision sidecar configured: add a model folder '{VISION_SIDECAR_ALIAS}' "
                     f"with a small VLM and its mmproj to give text-only models vision")
        # remove a stale container first: a previous sidecar may still exist (e.g. after
        # a describe timeout or a wrapper restart) and `podman run --name` would refuse
        await _podman_exec("rm", "--ignore", "-f", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
        args = _sidecar_run_args(entry, _host_mem_total_mib(), ENGINE_RAM_RESERVE_MB)
        rc, _out, err = await _podman_exec(*args, timeout=PODMAN_TIMEOUT_S * 4)
        if rc != 0:
            raise HTTPException(503, f"Vision sidecar failed to start: {err.strip()[:300]}")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + VISION_SIDECAR_LOAD_TIMEOUT_S
        ok = False
        async with httpx.AsyncClient() as client:
            while True:
                try:
                    r = await client.get(
                        f"http://{VISION_SIDECAR_CONTAINER}:{ENGINE_PORT}/health", timeout=2.0)
                    if r.status_code == 200:
                        ok = True
                        break
                except httpx.HTTPError:
                    pass
                if loop.time() > deadline:
                    break
                await asyncio.sleep(0.2)
        if not ok:
            await _podman_exec("rm", "--ignore", "-f", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
            raise HTTPException(
                503, f"Vision sidecar did not become ready within {VISION_SIDECAR_LOAD_TIMEOUT_S:.0f}s")
        _vision_sidecar_started = True
        _vision_sidecar_last_used = loop.time()
        log.info("Vision sidecar ready (%s)", VISION_SIDECAR_ALIAS)


async def _sidecar_describe(url: str, question: str) -> str:
    """Ask the sidecar to describe one image (CPU VLM, OpenAI chat with an image part)."""
    global _vision_sidecar_started
    prompt = VISION_DESCRIBE_PROMPT
    if question:
        prompt += f" La consulta del usuario es: {question.strip()[:500]!r}. Enfocate en lo que necesita."
    prompt += " Respondé solo con la descripción."
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": url}}]}],
        "max_tokens": 1024, "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False}}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            r = await client.post(
                f"http://{VISION_SIDECAR_CONTAINER}:{ENGINE_PORT}/v1/chat/completions", json=body)
        if r.status_code != 200:
            raise HTTPException(503, f"Vision sidecar error {r.status_code}: {r.text[:300]}")
        text = ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip()
        if not text:
            raise HTTPException(503, "Vision sidecar returned an empty description")
        return text
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        _vision_sidecar_started = False  # it may be gone: the next request restarts it
        raise HTTPException(503, f"Vision sidecar unreachable: {exc}") from exc


async def _host_addrs(host: str) -> list[str]:
    """IP addresses a host resolves to (to refuse internal targets: SSRF guard)."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def _ip_is_private(addr: str) -> bool:
    """Anything not globally routable is refused: private, loopback, link-local, CGNAT
    (100.64/10, the Tailscale range on this appliance), documentation and reserved."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified)


async def _check_image_url(url: str) -> str:
    """Validate an http(s) image URL (scheme + not a non-public target); returns url."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError as exc:
        raise HTTPException(400, f"malformed image URL: {url[:80]!r}") from exc
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise HTTPException(400, f"image URL must be http(s): {url[:80]!r}")
    if VISION_ALLOW_PRIVATE_URLS:
        return url
    try:
        addrs = await _host_addrs(host)
    except (OSError, UnicodeError, ValueError) as exc:
        raise HTTPException(400, f"image URL host does not resolve: {host!r}") from exc
    if not addrs or any(_ip_is_private(a) for a in addrs):
        raise HTTPException(
            400, f"image URL points to a private/loopback address ({parts.hostname!r}); "
                 f"refused (set VISION_ALLOW_PRIVATE_URLS=on to allow internal services)")
    return url


async def _fetch_image_url(url: str) -> str:
    """Download an http(s) image (<= VISION_URL_MAX_BYTES, image/* content type, at most
    3 redirects each re-validated) and return it as a data: URL."""
    cur = url
    loop = asyncio.get_running_loop()
    deadline = loop.time() + VISION_URL_TOTAL_DEADLINE_S
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(VISION_URL_TIMEOUT_S),
                                     follow_redirects=False) as client:
            for _hop in range(4):  # the URL plus at most 3 redirects
                await _check_image_url(cur)
                async with client.stream(
                        "GET", cur, headers={"User-Agent": VISION_USER_AGENT, "Accept": "image/*"}) as r:
                    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                        nxt = urljoin(cur, r.headers["location"])
                        if urlsplit(cur).scheme.lower() == "https" and urlsplit(nxt).scheme.lower() != "https":
                            raise HTTPException(400, "image URL redirected from https to http; refused")
                        cur = nxt
                        continue
                    if r.status_code != 200:
                        raise HTTPException(502, f"image URL returned HTTP {r.status_code}")
                    ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
                    if not ctype.startswith("image/"):
                        raise HTTPException(
                            400, f"image URL is not an image (Content-Type {ctype or 'missing'})")
                    buf = bytearray()
                    async for chunk in r.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > VISION_URL_MAX_BYTES:
                            raise HTTPException(
                                400, f"image too large (> {VISION_URL_MAX_BYTES // (1024 * 1024)} MiB)")
                        if loop.time() > deadline:
                            raise HTTPException(
                                504, f"image URL download took longer than {VISION_URL_TOTAL_DEADLINE_S:.0f}s")
                    return (f"data:{ctype};base64," + base64.b64encode(bytes(buf)).decode())
            raise HTTPException(400, "image URL redirected too many times")
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"could not download image URL: {exc}") from exc


async def _describe_image(url: str, question: str) -> str:
    """Cached description of one image (data URL); identical images are asked once."""
    global _vision_sidecar_last_used
    key = hashlib.sha256(url.encode()).hexdigest()
    if key in _vision_cache:
        _vision_cache.move_to_end(key)
        return _vision_cache[key]
    source = url if url.startswith("data:") else await _fetch_image_url(url)
    await _ensure_vision_sidecar()
    desc = await _sidecar_describe(source, question)
    _vision_cache[key] = desc
    while len(_vision_cache) > VISION_CACHE_SIZE:
        _vision_cache.popitem(last=False)
    _vision_sidecar_last_used = asyncio.get_running_loop().time()
    return desc


async def _apply_vision_bridge(body: dict, model_args: dict) -> bool:
    """Give vision to a model without mmproj: describe each image part with the
    sidecar and replace it by the text description in place."""
    if "mmproj" in model_args:            # native vision: untouched
        return False
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return False
    changed = False
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        question = " ".join(p.get("text", "") for p in content
                            if isinstance(p, dict) and p.get("type") == "text")
        parts, did = [], False
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in ("image_url", "input_image"):
                parts.append(part)
                continue
            io = part.get("image_url", part.get("input_image"))
            url = io if isinstance(io, str) else (io or {}).get("url", "")
            low = url.lower() if isinstance(url, str) else ""
            if not (low.startswith("data:") or low.startswith("http://") or low.startswith("https://")):
                raise HTTPException(
                    400, "image_url must be a data: URL or an http(s) URL for a model without vision")
            desc = await _describe_image(url, question)
            parts.append({"type": "text",
                          "text": "[Imagen adjunta descrita por un modelo de visión; el modelo "
                                  f"de texto no puede ver la imagen directamente.\n{desc}]"})
            did = changed = True
        if did:
            msg["content"] = parts
    return changed


async def _stop_idle_vision_sidecar() -> bool:
    """Stop the sidecar container when it has not been used for ENGINE_IDLE_UNLOAD_S."""
    global _vision_sidecar_started, _vision_sidecar_last_used
    if not _vision_sidecar_started:
        return False
    if ENGINE_IDLE_UNLOAD_S <= 0 or _vision_sidecar_last_used is None:
        return False
    idle = asyncio.get_running_loop().time() - _vision_sidecar_last_used
    if idle < ENGINE_IDLE_UNLOAD_S:
        return False
    log.info("Vision sidecar idle for %.0f s; stopping (RAM freed)", idle)
    try:
        await _podman_exec("stop", "--ignore", "-t", "2", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
        await _podman_exec("rm", "--ignore", "-f", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
    except PodmanTimeout as exc:
        log.warning("Podman timed out stopping the vision sidecar: %s", exc)
    _vision_sidecar_started = False
    _vision_sidecar_last_used = None
    return True
ENGINE_ERROR_LINES = 4      # error lines of the engine log quoted in the 503


def _host_mem_total_mib(meminfo: str | Path = "/proc/meminfo") -> int | None:
    """Host RAM total in MiB (the container sees the host's /proc/meminfo)."""
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024)
    except (OSError, ValueError, IndexError):
        pass
    return None


async def _warmup_engine(engine: str | None = None) -> None:
    """One 1-token request so CUDA graphs / the MTP draft context exist before the
    VRAM reserve is measured (they are allocated on the first decode).

    `engine` is passed explicitly: the warm-up runs inside start_engine, before
    active_alias is set, so the active-engine lookup would find nothing."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        await client.post(
            f"http://{ENGINE_CONTAINER}:{ENGINE_PORT}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            headers=_engine_auth_headers(engine or _active_engine_name()))


async def _free_vram_mib(image: str) -> int | None:
    """Free VRAM via the host nvidia-smi (CDI injects it when the GPU is attached)."""
    try:
        rc, out, _err = await _podman_exec(
            "run", "--rm", "--pull", "never", "--device", "nvidia.com/gpu=all",
            "--security-opt", "label=disable", "--entrypoint", "nvidia-smi", image,
            "--query-gpu=memory.free", "--format=csv,noheader,nounits",
            timeout=PODMAN_TIMEOUT_S)
        if rc == 0:
            return int(out.strip().splitlines()[0].strip())
    except (PodmanTimeout, ValueError, IndexError):
        pass
    return None


def _engine_error_summary(log_text: str) -> str:
    """The last error lines of a llama-server log (" E " / error / failed / abort)."""
    lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
    errors = [ln for ln in lines
              if " E " in f" {ln} " or any(w in ln.lower() for w in ("error", "failed", "abort"))]
    picked = (errors or lines)[-ENGINE_ERROR_LINES:]
    return " | ".join(picked)[:800]


async def _engine_exit_reason() -> str | None:
    """None while the engine container runs; otherwise why it is gone (exit code + log).

    Only a definite answer kills the load: a podman hiccup (timeout, error, empty
    output) returns None so the loop keeps polling /health until load_timeout."""
    try:
        rc, out, _err = await _podman_exec(
            "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", ENGINE_CONTAINER,
            timeout=PODMAN_TIMEOUT_S)
        if rc != 0:
            gone = await podman_rc("container", "exists", ENGINE_CONTAINER,
                                   timeout=PODMAN_TIMEOUT_S)
            return "container disappeared" if gone == 1 else None
    except PodmanTimeout:
        log.warning("podman inspect timed out while %s loads; still waiting", ENGINE_CONTAINER)
        return None
    parts = out.split()
    if not parts:
        return None
    status = parts[0]
    if status in ("running", "created", "configured", "initialized"):
        return None
    code = parts[1] if len(parts) > 1 else "?"
    try:
        _rc, lout, lerr = await _podman_exec("logs", "--tail", "60", ENGINE_CONTAINER,
                                             timeout=PODMAN_TIMEOUT_S)
    except PodmanTimeout:  # the exit is known; only the log excerpt is lost
        lout = lerr = ""
    summary = _engine_error_summary(f"{lout}\n{lerr}")
    return f"exit code {code}" + (f": {summary}" if summary else "")


async def start_engine(entry: dict) -> None:
    """Stop the active engine, wait out the VRAM cooldown, start the target.

    The engine runs without --rm so a crash during load keeps its logs: the load
    loop checks the container every ENGINE_EXIT_CHECK_S and, if it exited, fails
    at once with the exit code and the engine's last error lines (stop_engine()
    removes the container afterwards)."""
    global active_alias, _engine_key
    _validate_engine_entry(entry)  # a bad config must not unload the running engine
    await stop_engine()
    # NVIDIA driver needs time to release the eGPU memory map
    await asyncio.sleep(VRAM_COOLDOWN_S)
    # Engines that require a key get a fresh random one per launch (independent of
    # WRAPPER_API_KEY, which must never reach an engine's argv/env).
    try:
        _engine_key = secrets.token_urlsafe(32) if entry["engine"] in AUTH_ENGINES else ""
        env_args = _engine_env_args(entry, _engine_key)  # raises before any podman run

        models_host = MODELS_HOST_DIR or "/models"
        image = f"ghcr.io/{GH_USER}/{entry['engine']}:latest"
        if ENGINE_PULL:
            try:
                await podman("pull", "--quiet", image, check=True, timeout=PODMAN_PULL_TIMEOUT_S)
            except Exception as exc:
                log.warning("Image pull failed for %s; using local image if present: %s", image, exc)
        port = ENGINE_PORTS.get(entry["engine"])
        run_args = [
            "run", "-d",
            "--name", ENGINE_CONTAINER,
            "--network", ENGINE_NETWORK,
            "--device", "nvidia.com/gpu=all",
            # SELinux (enforcing on uCore): container_t is denied the nvidia device
            # nodes (xserver_misc_device_t). label=disable lets the engine reach the GPU.
            "--security-opt", "label=disable",
        ]
        if port:  # publish the engine on its dedicated host port (5121-5127, 5129)
            run_args += ["-p", f"{port}:{ENGINE_PORT}"]
        run_args += _engine_volume_args(entry["engine"])
        if entry["engine"] == ENGINE_FERMION:
            # the image runs as uid 1000 and writes HOME=/data: map it to the host user
            run_args += ["--userns=keep-id"]
        for k, v in env_args.items():
            run_args += ["-e", f"{k}={v}"]
        if ENGINE_RAM_RESERVE_MB > 0:
            total = _host_mem_total_mib()
            if total and total > ENGINE_RAM_RESERVE_MB:
                # cgroup cap: the engine cannot take more than the host minus the reserve
                run_args += ["--memory", f"{total - ENGINE_RAM_RESERVE_MB}m"]
            else:
                log.warning("MemTotal unknown or below the reserve; ENGINE_RAM_RESERVE_MB cap not applied")
        run_args += ["-v", f"{models_host}:/models:ro,z", image, *build_engine_command(entry, _engine_key)]
        await podman(*run_args)
    except BaseException:
        # no engine is up: do not leave a key set for a container that never started
        _engine_key = ""
        raise

    timeout = float(entry["args"].get("load_timeout", DEFAULT_LOAD_TIMEOUT_S))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout  # Fix 8: get_running_loop
    next_exit_check = loop.time() + ENGINE_EXIT_CHECK_S
    async with httpx.AsyncClient() as client:
        try:
            while True:
                try:
                    r = await client.get(
                        f"http://{ENGINE_CONTAINER}:{ENGINE_PORT}/health", timeout=2.0)
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if loop.time() >= next_exit_check:
                    next_exit_check = loop.time() + ENGINE_EXIT_CHECK_S
                    reason = await _engine_exit_reason()
                    if reason:
                        log.error("Engine for %s exited during load: %s", entry["alias"], reason)
                        await stop_engine()
                        raise HTTPException(
                            503, f"Engine for {entry['alias']!r} exited during load ({reason})")
                if loop.time() > deadline:  # Fix 8
                    await stop_engine()
                    raise HTTPException(503, f"Engine for {entry['alias']!r} failed health check")
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            # Shield the cleanup so a second cancellation cannot interrupt it,
            # and never let a cleanup failure replace the cancellation signal.
            try:
                await asyncio.shield(stop_engine())
            except Exception as exc:
                log.error("Cleanup after cancelled engine start failed: %s", exc)
            raise

    if ENGINE_VRAM_RESERVE_MB > 0:
        try:
            await _warmup_engine(entry["engine"])
        except Exception as exc:  # noqa: BLE001 - a failed warm-up only risks a wrong measure
            log.warning("Warm-up request failed (%s); measuring VRAM as loaded", exc)
        free = await _free_vram_mib(image)
        if free is None:
            log.warning("Could not measure free VRAM; ENGINE_VRAM_RESERVE_MB check skipped")
        elif free < ENGINE_VRAM_RESERVE_MB:
            await stop_engine()
            msg = (f"Engine for {entry['alias']!r} loaded but leaves only {free} MiB VRAM free "
                   f"(< reserve {ENGINE_VRAM_RESERVE_MB} MiB); lower ctx_size / KV or pick a "
                   f"smaller model so other processes keep their VRAM")
            log.error(msg)
            raise HTTPException(503, msg)

    # active_alias is written by acquire_engine under _guard
    log.info("Engine ready: %s (%s)", entry["alias"], entry["engine"])


async def acquire_engine(alias: str, entry: dict) -> None:
    """Ensure `alias` is the active engine and register this request as in-flight.

    Same-alias requests only bump the counter. A swap drains in-flight
    requests first, runs with the guard released, and admits no new
    requests until it finishes (single-swapper flag).
    """
    schema = await get_engine_schema(entry["engine"])
    if not _validate_args(entry["args"], f"model:{alias}", schema_flags=schema):
        unsupported = []
        if schema is not None and "extra" in entry["args"]:
            for item in entry["args"].get("extra", []):
                if isinstance(item, str) and item.startswith("-"):
                    flag_name = item.split("=", 1)[0]
                    if flag_name not in schema:
                        unsupported.append(flag_name)
        err_msg = f"Invalid arguments for engine {entry['engine']!r}"
        if unsupported:
            err_msg += f": unsupported flag {unsupported[0]!r}"
        raise HTTPException(503, err_msg)
    if WRAPPER_MODE == "persistent" and DEFAULT_MODEL and alias != DEFAULT_MODEL:
        raise HTTPException(
            400,
            f"Wrapper running in persistent mode locked to model {DEFAULT_MODEL!r}. "
            f"Requested model {alias!r} requires setting WRAPPER_MODE=dynamic."
        )

    global _swapping, _inflight, active_alias, _engine_idle_since
    # An engine idle for a while may have died since its last request (crash, OOM
    # kill): check it before trusting the fast path, so the request reloads it.
    now = asyncio.get_running_loop().time()
    if (active_alias == alias and _inflight == 0 and _engine_idle_since is not None
            and now - _engine_idle_since > ENGINE_IDLE_RECHECK_S):
        _engine_idle_since = now
        reason = await _engine_exit_reason()
        if reason:
            log.error("Idle engine for %s is gone (%s); reloading", alias, reason)
            async with _guard:
                if active_alias == alias and _inflight == 0 and not _swapping:
                    active_alias = None
    while True:
        async with _guard:
            if _swapping:
                await _guard.wait_for(lambda: not _swapping)
                continue
            if active_alias == alias:
                _inflight += 1
                return
            _swapping = True
            try:
                while _inflight > 0:
                    await _guard.wait()
            except BaseException:
                # Cancellation while draining: reset synchronously — the
                # guard is still held here, so this cannot be interrupted.
                _swapping = False
                _guard.notify_all()
                raise
        try:
            log.info("Swapping engine: %s -> %s", active_alias, alias)
            await start_engine(entry)
        except PodmanTimeout as exc:
            await _clear_swapping()
            log.error("Podman timed out during swap to %r: %s", alias, exc)
            raise HTTPException(503, f"Engine swap timed out for {alias!r}; retry") from exc
        except BaseException:
            await _clear_swapping()
            raise
        try:
            async with _guard:
                _swapping = False
                _inflight += 1
                active_alias = alias
                _guard.notify_all()
        except BaseException:
            await _clear_swapping()
            raise
        return


async def _clear_swapping() -> None:
    """Reset the swap flag; shielded so a second cancellation cannot leave it stuck."""
    async def _do():
        global _swapping
        async with _guard:
            _swapping = False
            _guard.notify_all()
    await asyncio.shield(_do())


async def acquire_audio_gpu(alias: str, start_fn) -> None:
    """Acquire the exclusive GPU slot for an audio model, draining and stopping any active engine."""
    global _swapping, _inflight, active_alias
    while True:
        async with _guard:
            if _swapping:
                await _guard.wait_for(lambda: not _swapping)
                continue
            if active_alias == alias:
                _inflight += 1
                return
            _swapping = True
            try:
                while _inflight > 0:
                    await _guard.wait()
            except BaseException:
                _swapping = False
                _guard.notify_all()
                raise
        try:
            log.info("Swapping GPU engine: %s -> %s", active_alias, alias)
            await stop_engine()
            await asyncio.sleep(VRAM_COOLDOWN_S)
            await start_fn()
        except PodmanTimeout as exc:
            await _clear_swapping()
            log.error("Podman timed out during audio GPU swap to %r: %s", alias, exc)
            raise HTTPException(503, f"Audio GPU swap timed out for {alias!r}; retry") from exc
        except BaseException:
            await _clear_swapping()
            raise
        try:
            async with _guard:
                _swapping = False
                _inflight += 1
                active_alias = alias
                _guard.notify_all()
        except BaseException:
            await _clear_swapping()
            raise
        return


async def release_engine() -> None:
    global _inflight, _engine_idle_since
    async with _guard:
        _inflight -= 1
        if _inflight < 0:  # a release without its acquire: clamp and say so
            log.warning("release_engine without a matching acquire (inflight=%d)", _inflight)
            _inflight = 0
        if _inflight == 0:
            _engine_idle_since = asyncio.get_running_loop().time()
        _guard.notify_all()


async def _engine_died(alias: str | None) -> str | None:
    """After an upstream failure: why the engine is gone, or None if it still runs.

    A dead engine stops being the active alias, so the next request for the model
    reloads it instead of hitting the dead container (stop_engine() in start_engine
    removes it)."""
    global active_alias
    reason = await _engine_exit_reason()
    if not reason:
        return None
    log.error("Engine for %s died after load: %s", alias, reason)
    async with _guard:
        if active_alias == alias and not _swapping:
            active_alias = None
    return reason


def _died_detail(alias: str | None, reason: str) -> str:
    return f"Engine for {alias!r} died during the request ({reason}); the next request reloads it"


# Long prompts (100k+ tokens on a MoE at ~220 t/s) need minutes of prefill before the
# first token: the engine read timeout must outlast that, and a streaming client gets an
# SSE comment every ENGINE_KEEPALIVE_S so its own idle timeout does not fire meanwhile.
ENGINE_READ_TIMEOUT_S = _parse_podman_timeout("ENGINE_READ_TIMEOUT_S", 3600.0)
ENGINE_KEEPALIVE_S = 15.0
SSE_KEEPALIVE = b": keep-alive\n\n"   # SSE comment line: ignored by OpenAI clients


def _engine_timeout() -> httpx.Timeout:
    return httpx.Timeout(ENGINE_READ_TIMEOUT_S, connect=10.0)


async def _post_upstream(url: str, body: dict, alias: str) -> Response:
    engine = (_registry.get(alias) or {}).get("engine")
    try:
        async with httpx.AsyncClient(timeout=_engine_timeout()) as client:
            # headers only when the engine needs auth: llama-server engines keep the exact previous call
            auth = _engine_auth_headers(engine)
            r = await (client.post(url, json=body, headers=auth) if auth else client.post(url, json=body))
    except httpx.HTTPError as exc:
        reason = await _engine_died(alias)
        if reason:
            raise HTTPException(503, _died_detail(alias, reason)) from exc
        if isinstance(exc, httpx.TimeoutException):
            raise HTTPException(
                504, f"Engine for {alias!r} did not answer within ENGINE_READ_TIMEOUT_S="
                     f"{ENGINE_READ_TIMEOUT_S:.0f}s (very long prompt?); use stream=true, "
                     f"which keeps the connection alive during the prefill") from exc
        raise
    return Response(content=r.content, status_code=r.status_code, media_type="application/json")


def check_auth(request: Request) -> None:
    valid = _load_keys()
    if not valid:  # no keys configured at all → open mode
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    if token in valid:
        return
    raise HTTPException(401, "Invalid or missing API key")


def _read_cli_providers() -> dict:
    try:
        with CLI_PROVIDERS_FILE.open("rb") as f:
            return tomllib.load(f).get("providers", {})
    except Exception as exc:
        log.error("Cannot read CLI providers from %s: %s", CLI_PROVIDERS_FILE, exc)
        return {}


_refresh_lock = asyncio.Lock()


async def refresh_catalog() -> dict:
    """Ask the agents what they offer now; one refresh at a time."""
    async with _refresh_lock:
        result = await catalog.refresh(_read_cli_providers(), _catalog_state,
                                       list_models=acp_proxy.list_models,
                                       resolve_alias=acp_proxy.resolve_claude_alias,
                                       list_extra=acp_proxy.list_agy_cli_models)
    scan_cli_registry()  # publish immediately
    return result


async def refresh_api_limits() -> dict:
    """Learn each API provider's real context windows from its /models endpoint.

    The provider's key is sent only to that provider's own base_url. Failures keep the
    previous values (never blank a known window because of a transient error).
    """
    global _api_limits, _api_limits_version, _api_limits_attempted
    _api_limits_attempted = time.time()
    try:
        with API_PROVIDERS_FILE.open("rb") as f:
            providers = tomllib.load(f).get("providers", {})
    except Exception as exc:
        log.warning("API limits refresh skipped, cannot read %s: %s", API_PROVIDERS_FILE, exc)
        return {"ok": False, "error": str(exc)}
    learned: dict[str, dict[str, dict[str, int]]] = {}
    errors: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
        for name, pdata in providers.items():
            if not isinstance(pdata, dict):
                continue
            base_url = str(pdata.get("base_url") or "").rstrip("/")
            api_key = str(pdata.get("api_key") or "")
            if not base_url.startswith(("http://", "https://")) or not api_key:
                continue
            try:
                r = await client.get(base_url + "/models", headers={"Authorization": f"Bearer {api_key}"})
                r.raise_for_status()
                learned[name] = ctxlimits.parse_upstream_limits(r.json())
            except Exception as exc:  # network, HTTP status, bad JSON: keep what we knew
                errors[name] = f"{type(exc).__name__}: {exc}"
                log.warning("API limits for provider %r unavailable: %s", name, errors[name])
                if name in _api_limits:
                    learned[name] = _api_limits[name]
    if learned != _api_limits:
        _api_limits = learned
        _api_limits_version += 1
        log.info("API context limits updated: %s", {p: len(m) for p, m in learned.items()})
    return {"ok": not errors, "errors": errors, "providers": {p: len(m) for p, m in _api_limits.items()}}


async def _idle_unload_if_due() -> str | None:
    """Stop the engine (freeing VRAM and RAM) when it served nothing for ENGINE_IDLE_UNLOAD_S."""
    global active_alias, _swapping, _engine_idle_since
    idle_limit = (
        audio.AUDIO_IDLE_UNLOAD_S
        if isinstance(active_alias, str) and active_alias.startswith("audio:") and audio.AUDIO_IDLE_UNLOAD_S > 0
        else ENGINE_IDLE_UNLOAD_S
    )
    if idle_limit <= 0 or active_alias is None:
        return None
    idle_since = _engine_idle_since
    if (_inflight > 0 or _swapping or idle_since is None
            or asyncio.get_running_loop().time() - idle_since < idle_limit):
        return None
    async with _guard:
        # re-read the stamp: a request may have used the engine while we waited
        idle_since = _engine_idle_since
        idle_limit = (
            audio.AUDIO_IDLE_UNLOAD_S
            if isinstance(active_alias, str) and active_alias.startswith("audio:") and audio.AUDIO_IDLE_UNLOAD_S > 0
            else ENGINE_IDLE_UNLOAD_S
        )
        if (_inflight > 0 or _swapping or active_alias is None or idle_since is None
                or asyncio.get_running_loop().time() - idle_since < idle_limit):
            return None
        prev = active_alias
        _swapping = True
    try:
        log.info("Engine %s idle for %.0f s; unloading to free VRAM and RAM", prev,
                 asyncio.get_running_loop().time() - idle_since)
        await stop_engine()
    except PodmanTimeout as exc:
        log.error("Podman timed out during idle unload (was: %r): %s", prev, exc)
    except BaseException:
        await _clear_swapping()
        raise
    try:
        async with _guard:
            _swapping = False
            _engine_idle_since = None
            active_alias = None
            _guard.notify_all()
    except BaseException:
        await _clear_swapping()
        raise
    log.info("Idle engine unloaded (was: %s), VRAM and RAM freed", prev)
    return prev


async def _maintenance_loop() -> None:
    """Housekeeping: stale agent work dirs, catalog, and the idle-engine unload."""
    while True:
        try:
            await _idle_unload_if_due()
            await _stop_idle_vision_sidecar()
            await audio.stop_idle_sidecars()
            removed = acp_proxy.sweep_stale_workdirs()
            if removed:
                log.info("Removed %d stale agent work dir(s)", removed)
            due = _catalog_state.attempted_at is None or time.time() - _catalog_state.attempted_at >= CATALOG_REFRESH_S
            if due:
                await refresh_catalog()
            if _api_limits_attempted is None or time.time() - _api_limits_attempted >= API_LIMITS_REFRESH_S:
                await refresh_api_limits()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("maintenance cycle failed")
        await asyncio.sleep(MAINTENANCE_INTERVAL_S)


# Fix 10: lifespan handler replacing deprecated @app.on_event("startup")
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fix 7: startup validation
    if not MODELS_HOST_DIR:
        log.warning(
            "WARNING: MODELS_HOST_DIR is unset or empty — engine containers will mount /models "
            "which may not exist on the host. Set MODELS_HOST_DIR to the absolute host path."
        )
    # Verify the engine network exists. Bounded: a wedged podman socket at
    # startup must warn and continue, not hang application boot.
    try:
        rc = await podman_rc("network", "exists", ENGINE_NETWORK)
        if rc != 0:
            log.warning(f"Podman network {ENGINE_NETWORK!r} does not exist - continuing anyway")
    except PodmanTimeout as exc:
        log.warning("Podman network exists check timed out: %s - continuing anyway", exc)

    # Refuse to start if API key is empty and anonymous is not explicitly allowed
    if not API_KEY and not ALLOW_ANONYMOUS:
        raise RuntimeError(
            "WRAPPER_API_KEY is empty and ALLOW_ANONYMOUS is not 'true'. "
            "Refusing to run open. Set WRAPPER_API_KEY or set ALLOW_ANONYMOUS=true to override.")

    scan_registry()
    # Clean up any engine / vision sidecar left over from a previous wrapper run
    try:
        await stop_engine()
    except RuntimeError as exc:
        log.warning("Startup cleanup: %s", exc)
    try:
        await _podman_exec("rm", "--ignore", "-f", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
    except PodmanTimeout as exc:
        log.warning("Startup cleanup of the vision sidecar timed out: %s", exc)
    await audio.cleanup_containers()

    if WRAPPER_MODE == "persistent" and DEFAULT_MODEL:
        registry = scan_registry()
        if DEFAULT_MODEL in registry:
            log.info("WRAPPER_MODE='persistent': Pre-loading default model %r...", DEFAULT_MODEL)
            try:
                await start_engine(registry[DEFAULT_MODEL])
                global active_alias, _engine_idle_since
                async with _guard:
                    active_alias = DEFAULT_MODEL
                    _engine_idle_since = asyncio.get_running_loop().time()  # unused preload also ages
                log.info("WRAPPER_MODE='persistent': Default model %r is ready", DEFAULT_MODEL)
            except Exception as exc:
                log.error("Failed to pre-load persistent model %r: %s", DEFAULT_MODEL, exc)
        else:
            log.warning("DEFAULT_MODEL %r not in registry: %s", DEFAULT_MODEL, list(registry))

    maintenance = asyncio.create_task(_maintenance_loop())
    yield
    maintenance.cancel()

    # Deterministic shutdown cleanup, independent of task-cancellation races
    try:
        await stop_engine()
    except RuntimeError as exc:
        log.warning("Shutdown cleanup: %s", exc)
    try:
        await _podman_exec("rm", "--ignore", "-f", VISION_SIDECAR_CONTAINER, timeout=PODMAN_TIMEOUT_S)
    except PodmanTimeout as exc:
        log.warning("Shutdown cleanup of the vision sidecar timed out: %s", exc)
    await audio.cleanup_containers()


app = FastAPI(title="ai-wrapper", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(audio.build_router(sys.modules[__name__]))


# Fix 11: /health does NOT expose active_model (unauthenticated endpoint)
@app.get("/health")
async def health():
    return {"status": "ok"}


# Fix 11: authenticated /v1/status exposes active_model
@app.get("/v1/status")
async def status(request: Request):
    check_auth(request)
    return {"status": "ok", "active_model": active_alias}


@app.post("/v1/unload")
async def unload_engine(request: Request):
    """Stop the active engine and free VRAM.

    Drains in-flight requests first (same guard as a model swap), then
    stops the engine container and waits out the VRAM cooldown so the
    driver releases the memory map.  Use this before launching other
    GPU-heavy workloads (e.g. ComfyUI).
    """
    check_auth(request)
    global _swapping, active_alias
    while True:
        async with _guard:
            if _swapping:
                await _guard.wait_for(lambda: not _swapping)
                continue
            if active_alias is None:
                return {"status": "already_unloaded", "previous_model": None}
            _swapping = True
            try:
                while _inflight > 0:
                    await _guard.wait()
            except BaseException:
                _swapping = False
                _guard.notify_all()
                raise
        try:
            log.info("Unload requested (was: %s)", active_alias)
            prev = active_alias
            await stop_engine()
            await asyncio.sleep(VRAM_COOLDOWN_S)
        except PodmanTimeout as exc:
            await _clear_swapping()
            log.error("Podman timed out during unload (was: %r): %s", active_alias, exc)
            raise HTTPException(503, "Engine unload timed out; retry") from exc
        except BaseException:
            await _clear_swapping()
            raise
        try:
            async with _guard:
                _swapping = False
                active_alias = None
                _guard.notify_all()
        except BaseException:
            await _clear_swapping()
            raise
        log.info("Engine unloaded (was: %s), VRAM freed", prev)
        return {"status": "unloaded", "previous_model": prev}


def _build_model_items() -> list[dict]:
    """Every published model (local, CLI agent, API) with its taxonomy fields."""
    registry = scan_registry()
    items = []
    for alias, entry in registry.items():
        args = entry.get("args", {})
        has_vision = "mmproj" in args
        has_tools = bool(args.get("supports_tools", "--no-jinja" not in args.get("extra", [])))
        has_reasoning = bool(args.get("supports_reasoning", True))
        has_effort = bool(args.get("supports_reasoning_effort", True))
        ctx_len = int(args.get("ctx_size") or 4096)
        raw_max = args.get("default_max_tokens")
        max_out = int(raw_max) if raw_max is not None and int(raw_max) > 0 else (
            DEFAULT_MAX_TOKENS if DEFAULT_MAX_TOKENS > 0 else ctx_len
        )
        m_item = {
            "id": alias,
            "name": alias,
            "object": "model",
            "owned_by": entry.get("engine", "nuc"),
            "context_length": ctx_len,
            "max_tokens": max_out,
            "max_output_tokens": max_out,
            "limit": {"context": ctx_len, "output": max_out},
            "supports_vision": has_vision,
            "supports_tools": has_tools,
            "supports_function_calling": has_tools,
            "supports_reasoning": has_reasoning,
            "supports_reasoning_effort": has_effort,
            "capabilities": {
                "vision": has_vision,
                "tools": has_tools,
                "function_calling": has_tools,
                "reasoning": has_reasoning,
                "reasoning_effort": has_effort,
            },
            "modalities": ["text", "image"] if has_vision else ["text"],
        }
        items.append({**m_item, **taxonomy.classify(
            alias, kind="local", provider=entry.get("engine", "nuc"), args=args, meta=entry.get("meta"))})
    for model_id, centry in scan_cli_registry().items():
        ctx_len = centry["context_length"]
        max_out = centry.get("max_output_tokens", 8192)
        sup_reason = centry.get("supports_reasoning", True)
        sup_effort = centry.get("supports_reasoning_effort", True)
        sup_tools = centry.get("supports_tools", True)
        has_vision = centry.get("supports_vision", True)
        items.append({
            "id": model_id,
            "name": model_id,
            "object": "model",
            "owned_by": centry["provider"],
            "context_length": ctx_len,
            "max_tokens": max_out,
            "max_output_tokens": max_out,
            "limit": {"context": ctx_len, "output": max_out},
            "supports_vision": has_vision,
            "supports_tools": sup_tools,
            "supports_function_calling": sup_tools,
            "supports_reasoning": sup_reason,
            "supports_reasoning_effort": sup_effort,
            "capabilities": {
                "vision": has_vision,
                "tools": sup_tools,
                "function_calling": sup_tools,
                "reasoning": sup_reason,
                "reasoning_effort": sup_effort,
            },
            "modalities": ["text", "image"] if has_vision else ["text"],
            "prompt_budget_bytes": centry.get("prompt_budget_bytes"),
            **taxonomy.classify(model_id, kind="cli", provider=centry["provider"], meta=centry.get("meta")),
        })
    for model_id, aentry in scan_api_registry().items():
        ctx_len = aentry["context_length"]
        max_out = aentry.get("max_output_tokens", 8192)
        sup_reason = aentry.get("supports_reasoning", True)
        sup_effort = aentry.get("supports_reasoning_effort", False)
        sup_tools = aentry.get("supports_tools", True)
        has_vision = aentry.get("supports_vision", False)
        items.append({
            "id": model_id,
            "name": model_id,
            "object": "model",
            "owned_by": aentry["provider"],
            "context_length": ctx_len,
            "max_tokens": max_out,
            "max_output_tokens": max_out,
            "limit": {"context": ctx_len, "output": max_out},
            "supports_vision": has_vision,
            "supports_tools": sup_tools,
            "supports_function_calling": sup_tools,
            "supports_reasoning": sup_reason,
            "supports_reasoning_effort": sup_effort,
            "capabilities": {
                "vision": has_vision,
                "tools": sup_tools,
                "function_calling": sup_tools,
                "reasoning": sup_reason,
                "reasoning_effort": sup_effort,
            },
            "modalities": ["text", "image"] if has_vision else ["text"],
            "context_source": aentry.get("context_source"),
            **taxonomy.classify(model_id, kind="api", provider=aentry["provider"], meta=aentry.get("meta")),
        })
    return items


@app.get("/v1/models")
@app.get("/models")
@app.get("/api/models")
async def list_models(request: Request):
    check_auth(request)
    items = _build_model_items()
    return {
        "object": "list",
        "data": items,
        "models": items,
        "catalog": _catalog_state.snapshot(),
    }


@app.get("/v1/catalog")
async def model_catalog(request: Request, category: str | None = None):
    """Models grouped by category > subcategory, and by original provider."""
    check_auth(request)
    return taxonomy.group(_build_model_items(), category)


@app.get("/api/tags")
async def ollama_tags(request: Request):
    check_auth(request)
    registry = scan_registry()
    return {
        "models": [
            {
                "name": alias,
                "model": alias,
                "modified_at": "2026-07-28T00:00:00Z",
                "size": 7500000000,
                "digest": "sha256:0000",
                "details": {
                    "format": "gguf",
                    "family": "llama",
                    "parameter_size": "12B",
                    "quantization_level": "Q4_K_M"
                }
            }
            for alias, entry in registry.items()
        ]
    }


# --- API key management (admin) ---
# W1 fix: /admin/keys* require the bootstrap env key (admin), not any valid key.
# W3 fix: serialize KEYS_FILE read-modify-write with a lock (no TOCTOU race).
_keys_lock = asyncio.Lock()


def require_admin(request: Request) -> None:
    """Admin actions (mint/list/revoke keys) require the bootstrap env key."""
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    if not API_KEY or token != API_KEY:
        raise HTTPException(403, "Admin privileges required (bootstrap key)")


@app.post("/admin/catalog/refresh")
async def admin_refresh_catalog(request: Request):
    check_auth(request)
    changes = await refresh_catalog()
    limits = await refresh_api_limits()
    return {**changes, "catalog": _catalog_state.snapshot(), "api_limits": limits}


@app.post("/admin/keys")
async def mint_key(request: Request):
    """Mint a new sk-llama-<random> API key. Admin-only (bootstrap key)."""
    require_admin(request)
    new_key = "sk-llama-" + secrets.token_hex(24)
    async with _keys_lock:
        try:
            KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with KEYS_FILE.open("a") as f:
                f.write(new_key + "\n")
        except OSError as exc:
            raise HTTPException(500, f"Could not persist key: {exc}")
    log.info("Issued new API key via /admin/keys")
    return {"key": new_key}


@app.get("/admin/keys")
async def list_keys(request: Request):
    require_admin(request)
    keys = sorted(_load_keys())
    return {"count": len(keys), "keys": [k[:24] + "…" for k in keys]}


@app.delete("/admin/keys/{key}")
async def revoke_key(key: str, request: Request):
    # W2 fix: revoke by EXACT key match (no prefix over-revoke / DoS).
    require_admin(request)
    if len(key) < 32:
        raise HTTPException(400, "Provide the full key to revoke (exact match)")
    async with _keys_lock:
        file_keys = [k for k in _load_keys() if k != API_KEY]
        remaining = [k for k in file_keys if k != key]
        removed = len(file_keys) - len(remaining)
        try:
            KEYS_FILE.write_text("\n".join(remaining) + ("\n" if remaining else ""))
        except OSError as exc:
            raise HTTPException(500, f"Could not persist: {exc}")
    return {"revoked": removed, "remaining_file_keys": len(remaining)}


_GENERATION_LIMIT_KEYS = ("max_tokens", "max_completion_tokens", "n_predict")


def _inject_default_max_tokens(body: dict, alias: str, entry: dict) -> None:
    """Inject a server-side default max_tokens into `body` when the client
    omitted every generation-length key (absent or explicit null). Never
    overwrites an explicit non-null value, including 0. Precedence:
    per-model [args].default_max_tokens > DEFAULT_MAX_TOKENS env (4096) >
    no injection when the resolved value is 0."""
    if any(body.get(k) is not None for k in _GENERATION_LIMIT_KEYS):
        return

    per_model = entry.get("args", {}).get("default_max_tokens")
    if per_model is not None:
        limit, source = per_model, "config"
    else:
        limit, source = DEFAULT_MAX_TOKENS, "env"

    if limit <= 0:
        return

    body["max_tokens"] = limit
    log.info("Default max_tokens injected: model=%s value=%d source=%s", alias, limit, source)


# Reasoning effort for local llama-server engines. Chat templates mostly ignore
# a per-request reasoning_effort, but llama-server honors a per-request
# thinking_budget_tokens, so effort is mapped to a thinking budget.
# -1 = unlimited, 0 = no thinking.
EFFORT_BUDGETS = {"none": 0, "off": 0, "low": 512, "medium": 2048, "high": 8192, "xhigh": -1, "max": -1}
EFFORT_ALIASES = {"mid": "medium", "med": "medium", "minimal": "low"}
LOCAL_DEFAULT_EFFORT = os.getenv("LOCAL_DEFAULT_EFFORT", "medium").strip().lower()
UNLIMITED_THINKING_MAX_TOKENS = 16384
ANSWER_HEADROOM_TOKENS = 2048


def _normalize_effort(value) -> str | None:
    if value is None:
        return None
    eff = str(value).strip().lower()
    eff = EFFORT_ALIASES.get(eff, eff)
    return eff if eff in EFFORT_BUDGETS else None


def _apply_local_effort(body: dict, client_set_limit: bool, supports_reasoning_effort: bool = True, pass_reasoning_effort: bool = False) -> None:
    """Translate reasoning_effort/effort into llama-server's thinking_budget_tokens.
    An explicit thinking_budget_tokens from the client always wins. When the client
    did not set a generation limit, max_tokens is widened so thinking cannot
    consume the whole answer."""
    raw = body.pop("effort", None)
    if body.get("reasoning_effort") is not None:
        raw = body["reasoning_effort"]
    eff = _normalize_effort(raw)
    if raw is not None and eff is None:
        log.warning("Ignoring unknown reasoning effort %r", raw)
    if eff is None:
        eff = _normalize_effort(LOCAL_DEFAULT_EFFORT) or "medium"
    passthrough_levels = ("none", "low", "medium", "high", "xhigh") if pass_reasoning_effort else ("low", "medium", "high")
    if supports_reasoning_effort and eff in passthrough_levels:
        body["reasoning_effort"] = eff  # templates that understand it (e.g. gpt-oss, Muse Glimmer)
    else:
        body.pop("reasoning_effort", None)

    log.info("Local reasoning effort: requested=%r applied=%s", raw, eff)
    if body.get("thinking_budget_tokens") is not None:
        return
    budget = EFFORT_BUDGETS[eff]
    if budget >= 0:
        body["thinking_budget_tokens"] = budget
    if client_set_limit:
        return
    current = body.get("max_tokens") or 0
    if budget < 0:
        body["max_tokens"] = max(current, UNLIMITED_THINKING_MAX_TOKENS)
    elif budget > 0 and current and current < budget + ANSWER_HEADROOM_TOKENS:
        body["max_tokens"] = budget + ANSWER_HEADROOM_TOKENS


def _normalize_messages(messages: list) -> list:
    """Merge consecutive messages with the same role (e.g. user/user, system/system)
    and fold any system/developer messages into the initial system message so strict
    Jinja chat templates (like Mistral/Violet-Lotus, Rocinante, Llama-3) never
    drop system instructions or throw alternation exceptions."""
    if not isinstance(messages, list) or not messages:
        return messages
    normalized = []
    for msg in messages:
        if not isinstance(msg, dict):
            normalized.append(msg)
            continue
        item = dict(msg)
        if item.get("role") == "developer":
            item["role"] = "system"
        role = item.get("role")
        content = item.get("content")
        if role == "system" and normalized and isinstance(normalized[0], dict) and normalized[0].get("role") == "system":
            prev_sys = normalized[0].get("content")
            if isinstance(prev_sys, str) and isinstance(content, str):
                normalized[0]["content"] = f"{prev_sys}\n\n{content}"
                continue
        if (
            normalized
            and isinstance(normalized[-1], dict)
            and normalized[-1].get("role") == role
            and role in ("system", "user", "assistant")
        ):
            prev_content = normalized[-1].get("content")
            if isinstance(prev_content, str) and isinstance(content, str):
                normalized[-1]["content"] = f"{prev_content}\n\n{content}"
            elif isinstance(prev_content, list) and isinstance(content, list):
                normalized[-1]["content"] = prev_content + content
            else:
                normalized.append(item)
        else:
            normalized.append(item)
    return normalized


def _canonical_tool_call_sig(call: dict) -> tuple[str, str]:
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = str(fn.get("name") or call.get("name") or "").strip()
    raw_args = fn.get("arguments") if "arguments" in fn else call.get("arguments", "")
    if isinstance(raw_args, dict):
        args = json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
    elif isinstance(raw_args, str):
        try:
            args = json.dumps(json.loads(raw_args), sort_keys=True, ensure_ascii=False)
        except ValueError:
            args = raw_args.strip()
    else:
        args = str(raw_args)
    return name, args


# Max consecutive identical assistant outputs (tool calls or plain text) tolerated
# before the loop guards intervene.
LOOP_GUARD_THRESHOLD = 6
# Floors applied (never lowered) to a request whose plain-text replies loop.
LOOP_GUARD_REPEAT_PENALTY = 1.1
LOOP_GUARD_PRESENCE_PENALTY = 0.5


def _detect_tool_loop(messages: list, threshold: int = LOOP_GUARD_THRESHOLD) -> str | None:
    """Return the tool name if the last ``threshold`` assistant turns repeated
    the exact same tool call(s) without a user turn in between."""
    if not isinstance(messages, list) or threshold < 2:
        return None
    sigs: list[tuple[tuple[str, str], ...]] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            break
        if role in ("tool", "system", "developer"):
            continue
        if role == "assistant":
            calls = msg.get("tool_calls")
            if not isinstance(calls, list) or not calls:
                break
            sigs.append(tuple(_canonical_tool_call_sig(c) for c in calls if isinstance(c, dict)))
            if len(sigs) >= threshold:
                break
    if len(sigs) < threshold:
        return None
    first = sigs[0]
    if first and all(s == first for s in sigs):
        return first[0][0] or "unknown"
    return None


def _apply_tool_loop_guard(body: dict, threshold: int = LOOP_GUARD_THRESHOLD) -> str | None:
    """Break runaway identical tool-call loops by stripping tools for this turn."""
    if not body.get("tools") or body.get("tool_choice") == "none":
        return None
    msgs = body.get("messages")
    repeated = _detect_tool_loop(msgs, threshold=threshold)
    if not repeated:
        return None
    log.warning("Tool loop detected (%s repeated >=%d times); forcing plain-text reply", repeated, threshold)
    body.pop("tools", None)
    body.pop("tool_choice", None)
    body.pop("parallel_tool_calls", None)
    msgs.append({
        "role": "user",
        "content": (
            f"[Loop guard]: You have called `{repeated}` identically {threshold}+ times in a row "
            "without making progress. Do not call any tools. Respond directly to the user in plain "
            "text explaining what you tried, what is blocking you, or what you need."
        ),
    })
    return repeated


def _reply_text(content) -> str:
    """Whitespace-normalized text of an assistant message (str or text parts)."""
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        )
    if not isinstance(content, str):
        return ""
    return " ".join(content.split())


def _detect_text_loop(messages: list, threshold: int = LOOP_GUARD_THRESHOLD) -> bool:
    """True if the last ``threshold`` assistant replies are the same plain text.

    User/tool/system turns between replies do not reset the streak (a user
    insisting on the same question still yields a loop); a tool-call turn, an
    empty reply or a different reply does.
    """
    if not isinstance(messages, list) or threshold < 2:
        return False
    seen: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        if msg.get("tool_calls"):
            break
        text = _reply_text(msg.get("content"))
        if not text or (seen and text != seen[0]):
            break
        seen.append(text)
        if len(seen) >= threshold:
            return True
    return False


def _apply_text_loop_guard(body: dict, threshold: int = LOOP_GUARD_THRESHOLD) -> bool:
    """Break runaway identical plain-text replies: add a note and raise the
    repetition penalties for this response (never lowering client values)."""
    msgs = body.get("messages")
    if not _detect_text_loop(msgs, threshold=threshold):
        return False
    log.warning("Text loop detected (>=%d identical replies); raising repetition penalties", threshold)
    body["repeat_penalty"] = max(float(body.get("repeat_penalty") or 0), LOOP_GUARD_REPEAT_PENALTY)
    body["presence_penalty"] = max(float(body.get("presence_penalty") or 0), LOOP_GUARD_PRESENCE_PENALTY)
    msgs.append({
        "role": "user",
        "content": (
            f"[Loop guard]: Your last {threshold}+ replies were identical. Do not repeat that reply. "
            "Answer differently: give new information, a different approach, or say plainly what "
            "is blocking you."
        ),
    })
    return True


_DATA_IMAGE_RE = re.compile(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", re.DOTALL)
_SAFE_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}


def _extract_message_content(content, temp_files: list[Path] | None = None,
                             images: list[dict] | None = None) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "text":
                    parts.append(str(item.get("text", "")))
                elif itype == "image_url" and (images is not None or temp_files is not None):
                    img_obj = item.get("image_url")
                    url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                    m = _DATA_IMAGE_RE.match(url.strip())
                    if m:
                        fmt = m.group(1).lower().split("+")[0]
                        if images is not None:
                            mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
                            images.append({"data": m.group(2), "mimeType": mime})
                        elif temp_files is not None:
                            ext = "jpg" if fmt == "jpeg" else (fmt if fmt in _SAFE_IMAGE_EXTS else "png")
                            try:
                                raw_bytes = base64.b64decode(m.group(2), validate=False)
                                fd, tmp_path = tempfile.mkstemp(prefix="aiw_img_", suffix=f".{ext}")
                                with os.fdopen(fd, "wb") as f:
                                    f.write(raw_bytes)
                                p = Path(tmp_path)
                                temp_files.append(p)
                                parts.append(f"[Attached image: {p}]")
                            except Exception as exc:
                                log.warning("Failed to decode base64 image for CLI prompt: %s", exc)
                    elif url.startswith(("http://", "https://")):
                        parts.append(f"[Attached image URL: {url}]")
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def _extract_message_text(content) -> str:
    return _extract_message_content(content)


def _format_tool_call_for_prompt(call: dict) -> str:
    """Render a past tool call in the same JSON shape the model must emit,
    so the history never teaches it a different (unparseable) syntax."""
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            pass
    return json.dumps({"tool_calls": [{"name": fn.get("name", "?"), "arguments": args or {}}]}, ensure_ascii=False)


def _format_tools_section(tools: list) -> str:
    """Describe the client's tools and the JSON protocol the CLI model must use
    to call them. The CLI never executes tools itself: the client does."""
    lines = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        params = json.dumps(fn.get("parameters") or {}, ensure_ascii=False)
        lines.append(f"- {fn['name']}: {fn.get('description', '').strip()}\n  parameters (JSON schema): {params}")
    if not lines:
        return ""
    return (
        "[Available Tools]\n"
        "You cannot run commands or tools yourself. The caller runs tools for you.\n"
        "To call one or more tools, reply with ONLY this JSON object and nothing else:\n"
        '{"tool_calls": [{"name": "<tool name>", "arguments": {<arguments object>}}]}\n'
        "After the caller runs them you will receive [Tool Result] messages. "
        "When no tool is needed, reply normally in plain text.\n"
        "Never claim an action was done unless a [Tool Result] confirms it.\n\n"
        + "\n".join(lines)
        + "\n\n"
    )


MIN_HISTORY_BYTES = 20_000
NOTE_RESERVE_BYTES = 700  # room for the "earlier messages are in a file" notes
SPILL_MAX_BYTES = 8_000_000
HISTORY_FILE = "conversation_history.md"
SYSTEM_FILE = "system_instructions_full.md"
LATEST_FILE = "latest_message_full.md"


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _shorten_middle(text: str, max_bytes: int, marker: str) -> str:
    """Keep the head and tail of ``text`` within ``max_bytes`` (UTF-8), joined by ``marker``."""
    if _utf8_len(text) <= max_bytes:
        return text
    room = max(0, max_bytes - _utf8_len(marker))
    head_b = int(room * 0.6)
    tail_b = room - head_b
    raw = text.encode("utf-8")
    head = raw[:head_b].decode("utf-8", errors="ignore")
    tail = raw[len(raw) - tail_b:].decode("utf-8", errors="ignore") if tail_b else ""
    return head + marker + tail


def _cap_spill(text: str) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= SPILL_MAX_BYTES:
        return text
    return "[... older content beyond the storage limit was dropped ...]\n" + \
        raw[len(raw) - SPILL_MAX_BYTES:].decode("utf-8", errors="ignore")


def _build_cli_prompt(messages: list, tools: list | None = None,
                      max_bytes: int | None = None,
                      native_images: bool = False):
    """Flatten OpenAI messages into one prompt for an agent CLI.

    Returns (prompt, temp_image_files, files) or, when ``native_images=True``,
    (prompt, temp_image_files, files, images). With ``max_bytes`` the prompt is fitted to
    that budget, and nothing is thrown away: the OLDEST turns (and an oversized system
    prompt or latest message) are written in full to ``files``, which the caller places in
    the agent's private working directory, and the prompt points at them. Some agents
    (agy) silently cut an oversized prompt at its END, which would lose exactly the latest
    messages and the question itself."""
    temp_files: list[Path] = []
    files: dict[str, str] = {}
    images: list[dict] = []
    if not isinstance(messages, list):
        return ("", temp_files, files, images) if native_images else ("", temp_files, files)
    system_parts: list[str] = []
    turn_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        text = _extract_message_content(
            msg.get("content"),
            temp_files=None if native_images else temp_files,
            images=images if native_images else None,
        )
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif role == "user":
            turn_parts.append(f"[User]: {text}")
        elif role == "assistant":
            if text:
                turn_parts.append(f"[Assistant]: {text}")
            for call in msg.get("tool_calls") or []:
                if isinstance(call, dict):
                    turn_parts.append(f"[Assistant Tool Call id={call.get('id', '')}]: {_format_tool_call_for_prompt(call)}")
        elif role == "tool":
            turn_parts.append(f"[Tool Result id={msg.get('tool_call_id', '')}]: {text}")
        else:
            turn_parts.append(f"[{role.capitalize()}]: {text}")

    if temp_files:
        system_parts.append(
            "The user attached image file(s) listed as [Attached image: <path>]. "
            "Read/inspect those image files before answering."
        )

    system_text = "\n\n".join(system_parts)
    tools_text = _format_tools_section(tools) if tools else ""  # once: it was duplicated before
    history_header = ("[Conversation History]\nYou are the Assistant continuing this multi-turn conversation. "
                      "Respond directly to the user's latest message as the Assistant, taking into account "
                      "all previous context.\n\n")
    tail = "\n\n[Assistant]:"
    history_note = ""

    if max_bytes and turn_parts:
        fixed_cap = max(0, max_bytes - MIN_HISTORY_BYTES - NOTE_RESERVE_BYTES - _utf8_len(tools_text)
                        - _utf8_len(history_header) - _utf8_len(tail))
        if system_text and _utf8_len("[System Instructions]\n" + system_text + "\n\n") > fixed_cap:
            log.warning("CLI prompt: system instructions shortened to fit %d bytes (full text saved to a file)", max_bytes)
            files[SYSTEM_FILE] = system_text
            marker = (f"\n[... the middle of these instructions was shortened to fit the model's input limit. "
                      f"The COMPLETE instructions are in the file ./{SYSTEM_FILE} in your working directory: "
                      f"read it before answering. ...]\n")
            system_text = _shorten_middle(system_text, max(0, fixed_cap - 24), marker)
        head_len = (_utf8_len("[System Instructions]\n" + system_text + "\n\n") if system_text else 0) + _utf8_len(tools_text)
        budget = max_bytes - head_len - _utf8_len(history_header) - _utf8_len(tail) - NOTE_RESERVE_BYTES
        kept: list[str] = []
        used = 0
        for part in reversed(turn_parts):
            size = _utf8_len(part) + 1
            if used + size > budget and kept:
                break
            kept.append(part)
            used += size
        kept.reverse()
        if used > budget:  # the newest turn alone is too big
            files[LATEST_FILE] = kept[-1]
            marker = (f"\n[... shortened to fit the model's input limit; the COMPLETE message is in the file "
                      f"./{LATEST_FILE} in your working directory ...]\n")
            kept[-1] = _shorten_middle(kept[-1], max(1000, budget - 1), marker)
        omitted = len(turn_parts) - len(kept)
        if omitted:
            log.warning("CLI prompt: %d oldest of %d turns moved to a file to fit %d bytes", omitted, len(turn_parts), max_bytes)
            files[HISTORY_FILE] = _cap_spill(
                "# Earlier part of this conversation (oldest first)\n\n" + "\n".join(turn_parts[:omitted]) + "\n")
            history_note = (f"[{omitted} earlier messages of this conversation are NOT shown below. They are saved, "
                            f"in order and in full, in the file ./{HISTORY_FILE} in your working directory. "
                            f"If the user's request may depend on earlier details, read that file before answering.]\n")
        turn_parts = kept

    prompt = ""
    if system_text:
        prompt += "[System Instructions]\n" + system_text + "\n\n"
    prompt += tools_text
    if turn_parts:
        prompt += history_header + history_note
        prompt += "\n".join(turn_parts)
        prompt += tail
    out = prompt.strip()
    return (out, temp_files, files, images) if native_images else (out, temp_files, files)


def _format_cli_prompt_with_images(messages: list, tools: list | None = None,
                                   max_bytes: int | None = None) -> tuple[str, list[Path]]:
    """Prompt and temp image files (spill files, if any, are dropped: use _build_cli_prompt)."""
    prompt, temp_files, _ = _build_cli_prompt(messages, tools, max_bytes)
    return prompt, temp_files


def _format_cli_prompt(messages: list, tools: list | None = None) -> str:
    """Convert OpenAI messages list into a consolidated CLI prompt (text only)."""
    prompt, _ = _format_cli_prompt_with_images(messages, tools=tools)
    return prompt


_CLI_EFFORT_LEVELS = {"low", "medium", "high", "xhigh", "max"}


def _extract_cli_effort(body: dict) -> str | None:
    """Extract and normalize reasoning effort for agy/claude CLIs."""
    raw = body.get("reasoning_effort")
    if raw is None and isinstance(body.get("reasoning"), dict):
        raw = body["reasoning"].get("effort")
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if val == "minimal":
        return "low"
    return val if val in _CLI_EFFORT_LEVELS else None


def _normalize_gguf_reasoning(body: dict) -> None:
    """Promote OpenAI/OpenRouter nested `reasoning.effort` to flat `reasoning_effort`
    so llama-server receives it when clients use the nested object shape."""
    if "reasoning_effort" not in body and isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort")
        if isinstance(effort, str) and effort.strip():
            body["reasoning_effort"] = effort.strip().lower()


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CALL_SYNTAX_RE = re.compile(r"([A-Za-z_][\w.-]*)\((\{.*\})\)", re.DOTALL)


def _parse_cli_tool_calls(text: str, tools: list | None) -> list[dict] | None:
    """Return OpenAI tool_calls when the CLI reply is a tool-call JSON object
    naming known tools; otherwise None (the reply is plain content)."""
    if not tools or not text:
        return None
    known = {
        t["function"]["name"]
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    }
    candidate = _JSON_FENCE_RE.sub("", text.strip()).strip()
    call_syntax = _CALL_SYNTAX_RE.fullmatch(candidate)
    if call_syntax and call_syntax.group(1) in known:
        # Tolerate `tool({...})`, a shape models sometimes copy from transcripts.
        candidate = json.dumps({"tool_calls": [{"name": call_syntax.group(1), "arguments": call_syntax.group(2)}]})
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(candidate[start:end + 1])
    except ValueError:
        return None
    raw_calls = data.get("tool_calls") if isinstance(data, dict) else None
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    calls = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            return None
        fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
        name = fn.get("name")
        if name not in known:
            log.warning("CLI model requested unknown tool %r; treating reply as text", name)
            return None
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return calls


async def _exec_cli(model_id: str, entry: dict, prompt: str, effort: str | None,
                    on_text=None, files: dict[str, str] | None = None,
                    images: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Run one turn through the agent's ACP server (see acp_proxy for the
    safety controls)."""
    sem = _get_cli_semaphore(entry["provider"], entry.get("max_concurrency", 2))
    timeout_s = float(entry.get("timeout_s", CLI_DEFAULT_TIMEOUT_S))
    async with sem:
        try:
            return await acp_proxy.run_turn(entry, model_id, prompt, effort=effort,
                                            timeout_s=timeout_s, on_text=on_text,
                                            files=files, images=images)
        except acp_proxy.AcpRefusal as exc:
            raise HTTPException(422, f"ACP provider {entry['provider']!r} refused the request: {exc}")
        except acp_proxy.AcpError as exc:
            status = 504 if "timed out" in str(exc) else 502
            raise HTTPException(status, f"ACP provider {entry['provider']!r} failed: {exc}")


_ACP_CMD_TOOLS = ("terminal", "bash", "shell", "run_command", "execute", "exec", "sh")
_ACP_READ_TOOLS = ("file", "read", "read_file", "view_file", "cat")
_ACP_WRITE_TOOLS = ("file", "write", "write_file", "edit_file", "save_file")
_ACP_CMD_KEYS = ("command", "cmd", "CommandLine", "script")
_ACP_PATH_KEYS = ("path", "file_path", "filePath", "Path", "file")
_ACP_CONTENT_KEYS = ("content", "text", "contents", "data")


def _client_tool_schemas(tools: list | None) -> dict[str, set[str]]:
    """name -> property names of every function tool the client offered."""
    out: dict[str, set[str]] = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        out[fn["name"]] = set(props) if isinstance(props, dict) else set()
    return out


def _pick_key(props: set[str], candidates: tuple[str, ...]) -> str:
    return next((k for k in candidates if k in props), candidates[0])


def _resolve_acp_tool_calls(calls: list | None, tools: list | None) -> list[dict]:
    """Translate the ACP agent's internal tool calls (named after Hermes'
    ``terminal``/``file``) into tools the client really offered, e.g. ``bash``
    for pi. Calls the client cannot execute are dropped: emitting a call to an
    unknown tool only makes the client error and the model retry in a loop."""
    client = _client_tool_schemas(tools)
    resolved: list[dict] = []
    for call in calls or []:
        name = call.get("name")
        args = call.get("arguments")
        args = args if isinstance(args, dict) else {}
        if name in client:
            resolved.append(call)
            continue
        target = None
        mapped_args: dict = {}
        if name == "terminal":
            target = next((n for n in _ACP_CMD_TOOLS if n in client), None)
            if target and args.get("command"):
                mapped_args = {_pick_key(client[target], _ACP_CMD_KEYS): args["command"]}
            else:
                target = None
        elif name == "file" and args.get("path"):
            action = args.get("action")
            if action == "read":
                target = next((n for n in _ACP_READ_TOOLS if n in client), None)
                if target:
                    mapped_args = {_pick_key(client[target], _ACP_PATH_KEYS): args["path"]}
            elif action == "write":
                target = next((n for n in _ACP_WRITE_TOOLS if n in client), None)
                if target:
                    mapped_args = {_pick_key(client[target], _ACP_PATH_KEYS): args["path"]}
                    if args.get("content") is not None:
                        mapped_args[_pick_key(client[target], _ACP_CONTENT_KEYS)] = args["content"]
        if target:
            resolved.append({"name": target, "arguments": mapped_args})
        else:
            log.warning("ACP tool call %r dropped: client offers no matching tool (%s)",
                        name, ", ".join(sorted(client)) or "none")
    return resolved


def _cli_message(text: str, tools: list | None, acp_tool_calls: list | None = None) -> tuple[dict, str]:
    if acp_tool_calls:
        resolved = _resolve_acp_tool_calls(acp_tool_calls, tools)
        if resolved:
            calls = [
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False) if isinstance(tc["arguments"], dict) else str(tc["arguments"]),
                    },
                }
                for tc in resolved
            ]
            return {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"
        if not text.strip():
            text = ("[ai-wrapper] The model asked to run a tool this client does not provide, "
                    "so the call was dropped. Retry without tools or expose a matching tool.")

    calls = _parse_cli_tool_calls(text, tools)
    if calls:
        return {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"
    return {"role": "assistant", "content": text}, "stop"


async def _run_cli_completion(model_id: str, entry: dict, prompt: str, effort: str | None = None,
                              tools: list | None = None, files: dict[str, str] | None = None,
                              images: list[dict] | None = None) -> JSONResponse:
    text, acp_tool_calls = await _exec_cli(model_id, entry, prompt, effort, files=files, images=images)
    message, finish = _cli_message(text, tools, acp_tool_calls)
    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })


def _could_start_tool_call(text: str, known_names: set[str]) -> bool:
    s = text.lstrip()
    if not s:
        return True
    if s.startswith(("{", "`")):
        return True
    return any(name.startswith(s) or s.startswith(f"{name}(") for name in known_names)


async def _stream_cli_completion(model_id: str, entry: dict, prompt: str, request: Request,
                                 effort: str | None = None, tools: list | None = None,
                                 files: dict[str, str] | None = None,
                                 images: list[dict] | None = None):
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def chunk(delta: dict, finish: str | None = None) -> bytes:
        payload = {
            "id": chat_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    def error(message: str, code: int) -> bytes:
        return f"data: {json.dumps({'error': {'message': message, 'code': code}})}\n\n".encode()

    known_names = {
        t["function"]["name"]
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    }
    queue: asyncio.Queue = asyncio.Queue()

    async def on_text(text: str) -> None:
        await queue.put(text)

    async def run() -> None:
        try:
            res = await _exec_cli(model_id, entry, prompt, effort, on_text=on_text, files=files, images=images)
            await queue.put(("DONE", res))
        except HTTPException as exc:
            await queue.put(exc)
        except Exception as exc:  # surfaced to the client, never swallowed
            log.error("ACP streaming error for %s: %s", model_id, exc)
            await queue.put(HTTPException(500, str(exc)))

    task = asyncio.create_task(run())
    decided_plain = not bool(tools)
    buf: list[str] = []
    sent_role = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), 1.0)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    return
                continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "DONE":
                full_text, acp_tool_calls = item[1]
                dropped = bool(acp_tool_calls) and not _resolve_acp_tool_calls(acp_tool_calls, tools)
                if decided_plain and (not acp_tool_calls or (dropped and full_text.strip())):
                    yield chunk({}, "stop")
                else:
                    message, finish = _cli_message(full_text, tools, acp_tool_calls)
                    if finish == "tool_calls":
                        deltas = [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]
                        yield chunk({"role": "assistant", "tool_calls": deltas})
                    else:
                        text_out = "".join(buf) if buf else (message["content"] or "")
                        if text_out:
                            delta = {"content": text_out} if sent_role else {"role": "assistant", "content": text_out}
                            yield chunk(delta)
                    yield chunk({}, finish)
                yield b"data: [DONE]\n\n"
                return
            if isinstance(item, HTTPException):
                yield error(str(item.detail), item.status_code)
                return
            if decided_plain:
                delta = {"content": item} if sent_role else {"role": "assistant", "content": item}
                sent_role = True
                yield chunk(delta)
            else:
                buf.append(item)
                joined = "".join(buf)
                if not _could_start_tool_call(joined, known_names):
                    decided_plain = True
                    delta = {"content": joined} if sent_role else {"role": "assistant", "content": joined}
                    sent_role = True
                    buf.clear()
                    yield chunk(delta)
    finally:
        if not task.done():
            task.cancel()


async def _stream_api(url: str, headers: dict, body: dict, request: Request, entry: dict):
    sem = _get_api_semaphore(entry["provider"], entry["max_concurrency"])
    try:
        async with sem:
            async with httpx.AsyncClient(timeout=httpx.Timeout(entry["timeout_s"])) as client:
                async with client.stream("POST", url, json=body, headers=headers) as r:
                    if r.status_code != 200:
                        raw = (await r.aread())[:4096].decode(errors="replace")
                        try:
                            err_payload = json.loads(raw)
                        except Exception:
                            err_payload = {"error": {"message": raw, "code": r.status_code}}
                        yield f"data: {json.dumps(err_payload)}\n\n".encode()
                        return
                    async for chunk in r.aiter_bytes():
                        if await request.is_disconnected():
                            break
                        yield chunk
    except httpx.HTTPError as exc:
        yield f"data: {json.dumps({'error': {'message': f'Upstream provider error: {exc}', 'code': 502}})}\n\n".encode()


async def _run_api_completion(model_id: str, entry: dict, body: dict, request: Request):
    """Passthrough a chat completion to an API-backed provider (OpenAI-compatible upstream)."""
    url = entry["base_url"] + "/chat/completions"
    headers = {"Authorization": f"Bearer {entry['api_key']}"}
    msgs = body.get("messages")
    if isinstance(msgs, list):
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        log.info("Incoming chat request: model=%s msgs=%d roles=%s tools_count=%d",
                 model_id, len(msgs), roles, len(body.get("tools") or []))
    if body.get("stream"):
        return StreamingResponse(
            _stream_api(url, headers, body, request, entry),
            media_type="text/event-stream")
    sem = _get_api_semaphore(entry["provider"], entry["max_concurrency"])
    async with sem:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(entry["timeout_s"])) as client:
                r = await client.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Upstream provider error: {exc}")
    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type="application/json")


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    check_auth(request)
    body = await request.json()
    _apply_tool_loop_guard(body)
    _apply_text_loop_guard(body)
    alias = body.get("model")
    registry = scan_registry()
    if alias not in registry:
        cli_registry = scan_cli_registry()
        alias = _cli_redirects.get(alias, alias) if alias not in cli_registry else alias
        if alias in cli_registry:
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            use_native_images = cli_registry[alias].get("provider") == "agy"
            built = _build_cli_prompt(
                body.get("messages", []), tools=tools,
                max_bytes=cli_registry[alias].get("prompt_budget_bytes"),
                native_images=use_native_images,
            )
            if use_native_images:
                prompt, temp_files, files, images = built
            else:
                prompt, temp_files, files = built
                images = None
            effort = _extract_cli_effort(body) or body.get("effort")
            try:
                if body.get("stream"):
                    return StreamingResponse(
                        _stream_cli_completion(alias, cli_registry[alias], prompt, request,
                                               effort=effort, tools=tools, files=files, images=images),
                        media_type="text/event-stream",
                    )
                return await _run_cli_completion(alias, cli_registry[alias], prompt, effort=effort,
                                                 tools=tools, files=files, images=images)
            finally:
                for p in temp_files:
                    p.unlink(missing_ok=True)
        api_registry = scan_api_registry()
        if alias in api_registry:
            too_big = ctxlimits.check_fits(body, api_registry[alias]["context_length"])
            if too_big:
                return JSONResponse(too_big, status_code=400)
            return await _run_api_completion(alias, api_registry[alias], body, request)
        available = list(registry) + list(cli_registry) + list(api_registry)
        raise HTTPException(404, f"Unknown model {alias!r}. Available: {available}")

    client_set_limit = any(body.get(k) is not None for k in _GENERATION_LIMIT_KEYS)
    # Preflight counts only the output the CLIENT asked for: the wrapper's own defaults
    # (DEFAULT_MAX_TOKENS, effort budgets) must not turn a request that fits into a 400.
    client_out = ctxlimits.requested_output_tokens(body)
    _inject_default_max_tokens(body, alias, registry[alias])
    _normalize_gguf_reasoning(body)
    model_args = registry[alias].get("args", {})
    if model_args.get("supports_reasoning", True):
        _apply_local_effort(body, client_set_limit, bool(model_args.get("supports_reasoning_effort", True)),
                            bool(model_args.get("reasoning_effort_passthrough", False)))
    else:
        for k in ("reasoning_effort", "effort", "thinking_budget_tokens"):
            body.pop(k, None)
    if "messages" in body:
        msgs = body["messages"]
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        log.info("Incoming chat request: model=%s msgs=%d roles=%s tools_count=%d",
                 alias, len(msgs), roles, len(body.get("tools") or []))
        body["messages"] = _normalize_messages(body["messages"])
    if "messages" in body and "mmproj" not in model_args:
        await _apply_vision_bridge(body, model_args)
    has_tools = bool(model_args.get("supports_tools", "--no-jinja" not in model_args.get("extra", [])))
    if not has_tools:
        for tool_key in ("tools", "tool_choice", "parallel_tool_calls"):
            body.pop(tool_key, None)

    stops = body.get("stop")
    if stops is None:
        body["stop"] = ["<|im_end|>", "<|endoftext|>"]
    elif isinstance(stops, str):
        if "<|im_end|>" not in stops:
            body["stop"] = [stops, "<|im_end|>"]
    elif isinstance(stops, list):
        if "<|im_end|>" not in stops:
            stops.append("<|im_end|>")
    # Per-model stops (config.toml [args].stop), e.g. ChatML tags leaked as
    # plain text by merges whose vocab lacks them as special tokens.
    model_stops = model_args.get("stop") or []
    if model_stops:
        merged = body["stop"] if isinstance(body["stop"], list) else [body["stop"]]
        body["stop"] = merged + [s for s in model_stops if s not in merged]

    local_ctx = int(model_args.get("ctx_size") or 0)
    if local_ctx:
        too_big = ctxlimits.check_fits(
            {"messages": body.get("messages"), "tools": body.get("tools"), "max_tokens": client_out}, local_ctx)
        if too_big:
            return JSONResponse(too_big, status_code=400)

    # Swap (if needed) and register this request as in-flight, atomically
    await acquire_engine(alias, registry[alias])
    try:
        await acquire_model_slot(alias, model_args)
    except BaseException:
        await release_engine()
        raise

    upstream = f"http://{ENGINE_CONTAINER}:{ENGINE_PORT}/v1/chat/completions"
    if body.get("stream"):
        # The generator owns the in-flight and queue slots: it releases them
        # when the stream ends, errors, or the client disconnects.
        return StreamingResponse(
            stream_upstream(upstream, body, request, alias),
            media_type="text/event-stream")

    try:
        return await _post_upstream(upstream, body, alias)
    finally:
        release_model_slot(alias)
        await release_engine()


async def _upstream_chunks(url: str, body: dict):
    """The whole engine exchange as one byte iterator: request, headers, body.

    llama-server sends its response headers only with the first token (after the
    prefill), so the keep-alive timer must already run while the headers are awaited.
    A non-200 answer becomes one SSE error event."""
    async with httpx.AsyncClient(timeout=_engine_timeout()) as client:
        auth = _engine_auth_headers(_active_engine_name())
        async with (client.stream("POST", url, json=body, headers=auth) if auth
                    else client.stream("POST", url, json=body)) as r:
            if r.status_code != 200:
                raw = (await r.aread())[:4096].decode(errors="replace")
                try:
                    err_payload = json.loads(raw)
                except Exception:
                    err_payload = {"error": {"message": raw, "code": r.status_code}}
                yield f"data: {json.dumps(err_payload)}\n\n".encode()
                return
            async for chunk in r.aiter_bytes():
                yield chunk


async def _with_keepalive(chunks, request: Request):
    """Relay `chunks`; while none arrives for ENGINE_KEEPALIVE_S, yield SSE_KEEPALIVE.

    The upstream iterator runs in its own task (cancelling a pending __anext__ would
    break the generator) behind a small queue (backpressure). A ping is only sent
    between SSE events, never inside one; stops when the client disconnects."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=64)
    done = object()

    async def pump():
        try:
            async with contextlib.aclosing(chunks) as it:
                async for c in it:
                    await queue.put(c)
            await queue.put(done)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
            await queue.put(exc)

    task = asyncio.create_task(pump())
    at_boundary = True  # nothing sent yet, or the last chunk closed an event
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), ENGINE_KEEPALIVE_S)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    return
                if at_boundary:
                    yield SSE_KEEPALIVE
                continue
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            if await request.is_disconnected():
                return
            at_boundary = item.endswith(b"\n\n")
            yield item
    finally:
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001 - cancellation/cleanup only
            pass


async def stream_upstream(url: str, body: dict, request: Request, alias: str | None = None):
    try:
        async for chunk in _with_keepalive(_upstream_chunks(url, body), request):
            yield chunk
    except httpx.HTTPError:
        reason = await _engine_died(alias) if alias else None
        if not reason:
            raise
        err = {"error": {"message": _died_detail(alias, reason), "code": 503}}
        # leading blank line: the cut may have left a partial SSE line behind
        yield f"\n\ndata: {json.dumps(err)}\n\n".encode()
    finally:
        if alias:
            release_model_slot(alias)
        await release_engine()

