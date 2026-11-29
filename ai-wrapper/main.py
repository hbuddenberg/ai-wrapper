"""VRAM Director: single OpenAI-compatible endpoint for the NUC appliance.

Discovers models from per-folder config.toml files, launches the matching
inference engine container through the host Podman socket, and enforces
strict VRAM isolation (only one engine runs at a time).
"""

import asyncio
import base64
import json
import logging
import os
import re
import secrets
import shutil
import sys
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
API_KEY = os.getenv("WRAPPER_API_KEY", "")
ALLOW_ANONYMOUS = os.getenv("ALLOW_ANONYMOUS", "").lower() == "true"
# Multi-key store: the env API_KEY (bootstrap, not revocable via API) plus any
# persisted keys in KEYS_FILE (minted via POST /admin/keys, individually revocable).
KEYS_FILE = Path(os.getenv("KEYS_FILE", "/app/api_keys.txt"))
CLI_PROVIDERS_FILE = Path(os.getenv("CLI_PROVIDERS_FILE", str(Path(__file__).parent / "cli_providers.toml")))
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

def _parse_engine_ports(env: str) -> dict:
    # Per-engine published host port. Engines are mutually exclusive on the GPU,
    # so only the active engine's port is live at a time. Override via ENGINE_PORTS.
    out = {"llama-cuda": 5121, "llama-atomic": 5122, "llama-tom": 5123}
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
                   "supports_reasoning_effort", "supports_tools"}
# Regex for extra items: --flag[=value] or bare value
_EXTRA_FLAG_RE = re.compile(r'^--[A-Za-z0-9][A-Za-z0-9_.:=-]*$')
_EXTRA_BARE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:=-]*$')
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
_cli_semaphores: dict[str, asyncio.Semaphore] = {}


def scan_cli_registry() -> dict[str, dict]:
    """Load CLI-backed proxy models from CLI_PROVIDERS_FILE with mtime caching."""
    global _cli_registry, _cli_registry_mtime
    try:
        mtime = CLI_PROVIDERS_FILE.stat().st_mtime
    except FileNotFoundError:
        _cli_registry = {}
        _cli_registry_mtime = None
        return {}

    if _cli_registry_mtime == mtime:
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
        models = pdata.get("models", {})
        if not isinstance(models, dict):
            continue
        for model_id, mdata in models.items():
            ctx_len = int(mdata.get("context_length", 128000)) if isinstance(mdata, dict) else 128000
            max_out = int(mdata.get("max_output_tokens", 8192)) if isinstance(mdata, dict) else 8192
            sup_reason = bool(mdata.get("supports_reasoning", True)) if isinstance(mdata, dict) else True
            sup_effort = bool(mdata.get("supports_reasoning_effort", True)) if isinstance(mdata, dict) else True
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
                "supports_reasoning": sup_reason,
                "supports_reasoning_effort": sup_effort,
                "supports_tools": sup_tools,
                "supports_vision": sup_vision,
            }
    _cli_registry = parsed
    _cli_registry_mtime = mtime
    _cli_semaphores.clear()
    return _cli_registry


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
    extra = args.get("extra")
    if extra is not None:
        if not isinstance(extra, list):
            log.error("Config %s: [args].extra must be a list of strings — excluded", cfg_path)
            return False
        for item in extra:
            if not isinstance(item, str):
                log.error("Config %s: [args].extra items must be strings — excluded", cfg_path)
                return False
            if not (_EXTRA_FLAG_RE.match(item) or _EXTRA_BARE_RE.match(item)):
                log.error("Config %s: [args].extra item %r is not a safe flag/value — excluded",
                          cfg_path, item)
                return False
            if schema_flags is not None and item.startswith("-"):
                flag_name = item.split("=", 1)[0]
                if flag_name not in schema_flags:
                    log.error("Config %s: flag %r is not supported by engine schema", cfg_path, flag_name)
                    return False
    draft = args.get("draft_model")
    if draft is not None and ("/" in draft or ".." in draft):
        log.error("Config %s: [args].draft_model %r must be a filename, not a path — excluded",
                  cfg_path, draft)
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
}  # accepted in config.toml, never a llama-server flag


def build_engine_command(entry: dict) -> list[str]:
    """Translate a config.toml [args] table into llama-server flags."""
    folder = f"/models/{entry['folder']}"
    # Guard by construction: every branch below reads the filtered dict, so a
    # future `if "default_max_tokens" in args:` branch is dead by construction.
    args = {k: v for k, v in entry["args"].items() if k not in _WRAPPER_ONLY_ARGS}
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
    global active_alias
    try:
        # Grace period 2s instead of 10s: llama-server is stateless inference,
        # no need to wait 10s for SIGTERM before SIGKILL during model swap.
        await podman("stop", "--ignore", "-t", "2", ENGINE_CONTAINER, check=False)
        await podman("rm", "--ignore", "-f", ENGINE_CONTAINER, check=False)
        # Verify the container is actually gone
        rc = await podman_rc("container", "exists", ENGINE_CONTAINER)
        if rc == 0:
            raise RuntimeError(f"Container {ENGINE_CONTAINER!r} still exists after stop+rm")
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


async def start_engine(entry: dict) -> None:
    """Stop the active engine, wait out the VRAM cooldown, start the target."""
    global active_alias
    await stop_engine()
    # NVIDIA driver needs time to release the eGPU memory map
    await asyncio.sleep(VRAM_COOLDOWN_S)

    models_host = MODELS_HOST_DIR or "/models"
    image = f"ghcr.io/{GH_USER}/{entry['engine']}:latest"
    port = ENGINE_PORTS.get(entry["engine"])
    run_args = [
        "run", "--rm", "-d",
        "--name", ENGINE_CONTAINER,
        "--network", ENGINE_NETWORK,
        "--device", "nvidia.com/gpu=all",
        # SELinux (enforcing on uCore): container_t is denied the nvidia device
        # nodes (xserver_misc_device_t). label=disable lets the engine reach the GPU.
        "--security-opt", "label=disable",
    ]
    if port:  # publish the engine on its dedicated host port (5121-5123)
        run_args += ["-p", f"{port}:{ENGINE_PORT}"]
    run_args += ["-v", f"{models_host}:/models:ro,z", image, *build_engine_command(entry)]
    await podman(*run_args)

    timeout = float(entry["args"].get("load_timeout", DEFAULT_LOAD_TIMEOUT_S))
    deadline = asyncio.get_running_loop().time() + timeout  # Fix 8: get_running_loop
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
                if asyncio.get_running_loop().time() > deadline:  # Fix 8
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


async def release_engine() -> None:
    global _inflight
    async with _guard:
        _inflight -= 1
        _guard.notify_all()


def check_auth(request: Request) -> None:
    valid = _load_keys()
    if not valid:  # no keys configured at all → open mode
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    if token in valid:
        return
    raise HTTPException(401, "Invalid or missing API key")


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
    # Clean up any engine left over from a previous wrapper run
    try:
        await stop_engine()
    except RuntimeError as exc:
        log.warning("Startup cleanup: %s", exc)

    if WRAPPER_MODE == "persistent" and DEFAULT_MODEL:
        registry = scan_registry()
        if DEFAULT_MODEL in registry:
            log.info("WRAPPER_MODE='persistent': Pre-loading default model %r...", DEFAULT_MODEL)
            try:
                await start_engine(registry[DEFAULT_MODEL])
                global active_alias
                async with _guard:
                    active_alias = DEFAULT_MODEL
                log.info("WRAPPER_MODE='persistent': Default model %r is ready", DEFAULT_MODEL)
            except Exception as exc:
                log.error("Failed to pre-load persistent model %r: %s", DEFAULT_MODEL, exc)
        else:
            log.warning("DEFAULT_MODEL %r not in registry: %s", DEFAULT_MODEL, list(registry))

    yield

    # Deterministic shutdown cleanup, independent of task-cancellation races
    try:
        await stop_engine()
    except RuntimeError as exc:
        log.warning("Shutdown cleanup: %s", exc)


app = FastAPI(title="ai-wrapper", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.get("/v1/models")
@app.get("/models")
@app.get("/api/models")
async def list_models(request: Request):
    check_auth(request)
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
        items.append(m_item)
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
        })
    return {
        "object": "list",
        "data": items,
        "models": items,
    }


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


_DATA_IMAGE_RE = re.compile(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", re.DOTALL)
_SAFE_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}


def _extract_message_content(content, temp_files: list[Path] | None = None) -> str:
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
                elif itype == "image_url" and temp_files is not None:
                    img_obj = item.get("image_url")
                    url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                    m = _DATA_IMAGE_RE.match(url.strip())
                    if m:
                        fmt = m.group(1).lower().split("+")[0]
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


def _format_cli_prompt_with_images(messages: list) -> tuple[str, list[Path]]:
    """Convert OpenAI messages list into a consolidated CLI prompt and temp image files."""
    temp_files: list[Path] = []
    if not isinstance(messages, list):
        return "", temp_files
    system_parts: list[str] = []
    turn_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        text = _extract_message_content(msg.get("content"), temp_files=temp_files)
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif role == "user":
            turn_parts.append(f"[User]: {text}")
        elif role == "assistant":
            turn_parts.append(f"[Assistant]: {text}")
        else:
            turn_parts.append(f"[{role.capitalize()}]: {text}")

    if temp_files:
        system_parts.append(
            "The user attached image file(s) listed as [Attached image: <path>]. "
            "Read/inspect those image files before answering."
        )

    prompt = ""
    if system_parts:
        prompt += "[System Instructions]\n" + "\n\n".join(system_parts) + "\n\n"
    prompt += "\n".join(turn_parts)
    return prompt.strip(), temp_files


def _format_cli_prompt(messages: list) -> str:
    """Convert OpenAI messages list into a consolidated CLI prompt (text only)."""
    prompt, _ = _format_cli_prompt_with_images(messages)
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


def _build_cli_command(entry: dict, model_id: str, prompt: str, effort: str | None = None) -> tuple[list[str], bytes | None]:
    """Build CLI argv and optional stdin bytes (for prompts > CLI_PROMPT_ARG_LIMIT)."""
    bin_path = _resolve_cli_binary(entry)
    provider = entry["provider"]
    use_stdin = len(prompt) > CLI_PROMPT_ARG_LIMIT
    effort_args = ["--effort", effort] if effort else []

    if provider == "agy":
        timeout_s = int(entry.get("timeout_s", CLI_DEFAULT_TIMEOUT_S))
        if use_stdin:
            cmd = [
                bin_path, "-p", "--input-format", "text",
                "--model", model_id,
                *effort_args,
                "--dangerously-skip-permissions",
                "--print-timeout", f"{timeout_s}s",
            ]
            return cmd, prompt.encode("utf-8")
        cmd = [
            bin_path, "-p", prompt,
            "--model", model_id,
            *effort_args,
            "--dangerously-skip-permissions",
            "--print-timeout", f"{timeout_s}s",
        ]
        return cmd, None

    if use_stdin:
        cmd = [
            bin_path, "-p", "--input-format", "text",
            "--model", model_id,
            *effort_args,
            "--dangerously-skip-permissions",
        ]
        return cmd, prompt.encode("utf-8")
    cmd = [
        bin_path, "-p", prompt,
        "--model", model_id,
        *effort_args,
        "--dangerously-skip-permissions",
    ]
    return cmd, None


def _build_cli_env(entry: dict) -> dict[str, str]:
    env = os.environ.copy()
    if entry.get("provider") == "claude":
        # claude CLI refuses --dangerously-skip-permissions as root unless IS_SANDBOX=1
        env["IS_SANDBOX"] = "1"
    return env


async def _run_cli_completion(
    model_id: str,
    entry: dict,
    prompt: str,
    effort: str | None = None,
    temp_files: list[Path] | None = None,
) -> JSONResponse:
    cmd, stdin_bytes = _build_cli_command(entry, model_id, prompt, effort=effort)
    sem = _get_cli_semaphore(entry["provider"], entry.get("max_concurrency", 2))
    timeout_s = float(entry.get("timeout_s", CLI_DEFAULT_TIMEOUT_S)) + 10.0

    try:
        async with sem:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=_build_cli_env(entry),
                stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out_b, err_b = await asyncio.wait_for(proc.communicate(input=stdin_bytes), timeout=timeout_s)
            except asyncio.TimeoutError:
                await _kill_and_reap(proc)
                raise HTTPException(504, f"CLI provider {entry['provider']!r} timed out after {timeout_s}s")
            except asyncio.CancelledError:
                await _kill_and_reap(proc)
                raise

        if proc.returncode != 0:
            err_txt = err_b.decode("utf-8", errors="replace").strip() or out_b.decode("utf-8", errors="replace").strip()
            raise HTTPException(502, f"CLI provider {entry['provider']!r} failed (rc={proc.returncode}): {err_txt}")

        content = out_b.decode("utf-8", errors="replace").strip()
        return JSONResponse({
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        })
    finally:
        for p in temp_files or ():
            p.unlink(missing_ok=True)


async def _stream_cli_completion(
    model_id: str,
    entry: dict,
    prompt: str,
    request: Request,
    effort: str | None = None,
    temp_files: list[Path] | None = None,
):
    cmd, stdin_bytes = _build_cli_command(entry, model_id, prompt, effort=effort)
    sem = _get_cli_semaphore(entry["provider"], entry.get("max_concurrency", 2))
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    try:
        async with sem:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=_build_cli_env(entry),
                stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                if stdin_bytes is not None and proc.stdin is not None:
                    proc.stdin.write(stdin_bytes)
                    await proc.stdin.drain()
                    proc.stdin.close()

                while True:
                    if await request.is_disconnected():
                        await _kill_and_reap(proc)
                        return
                    chunk = await proc.stdout.read(1024)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    payload = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n".encode()

                rc = await proc.wait()
                if rc != 0:
                    err_b = await proc.stderr.read() if proc.stderr else b""
                    err_txt = err_b.decode("utf-8", errors="replace").strip()
                    yield f"data: {json.dumps({'error': {'message': err_txt or f'CLI exited with code {rc}', 'code': 502}})}\n\n".encode()
                    return

                done_payload = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_payload)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                await _kill_and_reap(proc)
                raise
            except Exception as exc:
                await _kill_and_reap(proc)
                log.error("CLI streaming error for %s: %s", model_id, exc)
                yield f"data: {json.dumps({'error': {'message': str(exc), 'code': 500}})}\n\n".encode()
    finally:
        for p in temp_files or ():
            p.unlink(missing_ok=True)


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    check_auth(request)
    body = await request.json()
    alias = body.get("model")
    registry = scan_registry()
    if alias not in registry:
        cli_registry = scan_cli_registry()
        if alias in cli_registry:
            prompt, temp_files = _format_cli_prompt_with_images(body.get("messages", []))
            effort = _extract_cli_effort(body)
            if body.get("stream"):
                return StreamingResponse(
                    _stream_cli_completion(
                        alias, cli_registry[alias], prompt, request,
                        effort=effort, temp_files=temp_files,
                    ),
                    media_type="text/event-stream",
                )
            return await _run_cli_completion(
                alias, cli_registry[alias], prompt,
                effort=effort, temp_files=temp_files,
            )
        available = list(registry) + list(cli_registry)
        raise HTTPException(404, f"Unknown model {alias!r}. Available: {available}")

    _inject_default_max_tokens(body, alias, registry[alias])
    _normalize_gguf_reasoning(body)
    if "messages" in body:
        body["messages"] = _normalize_messages(body["messages"])
    if "--no-jinja" in registry[alias].get("args", {}).get("extra", []):
        for tool_key in ("tools", "tool_choice", "parallel_tool_calls"):
            body.pop(tool_key, None)

    # Swap (if needed) and register this request as in-flight, atomically
    await acquire_engine(alias, registry[alias])

    upstream = f"http://{ENGINE_CONTAINER}:{ENGINE_PORT}/v1/chat/completions"
    if body.get("stream"):
        # The generator owns the in-flight slot: it releases it when the
        # stream ends, errors, or the client disconnects.
        return StreamingResponse(
            stream_upstream(upstream, body, request),
            media_type="text/event-stream")

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
            r = await client.post(upstream, json=body)
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type="application/json")
    finally:
        await release_engine()


async def stream_upstream(url: str, body: dict, request: Request):
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
            async with client.stream("POST", url, json=body) as r:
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
    finally:
        await release_engine()

