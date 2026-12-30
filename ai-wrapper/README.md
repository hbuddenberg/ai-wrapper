# ai-wrapper — VRAM Director

Single OpenAI-compatible endpoint for the NUC AI appliance. Proxies requests to one of two inference engines (llama-atomic or llama-tom), hot-swapping between them while ensuring the RTX 3060 VRAM is never shared between engines.

## How it works

1. Client sends a request to `/v1/chat/completions` with a model alias (e.g. `qwen-32b-speed`)
2. `ai-wrapper` resolves the alias to an engine via the model registry (folder-based autodiscovery)
3. If a different engine is active, it stops it, waits 1.5 s for NVIDIA driver memory release, then starts the target engine via the host Podman socket. While the engine loads, the wrapper polls `/health` and every 2 s checks that the container is still running: if it exits during load (OOM, bad flag, missing MTP layers…), the request fails at once with `503 Engine for '<alias>' exited during load (exit code N: <last engine error lines>)` instead of waiting out `load_timeout`. The engine container is started without `--rm` so its logs survive the crash; the wrapper removes it after reading them.
   If the engine dies **after** loading (e.g. OOM on a long prompt), the request that hits it gets `503 Engine for '<alias>' died during the request (exit code N: ...); the next request reloads it` (as an SSE `error` event when streaming) and the model stops being the active engine, so the next request reloads it. An engine idle for more than 30 s is checked before reuse, so one that died while idle is reloaded transparently.
4. The request is proxied (streaming or non-streaming) to the engine's `llama-server` at port 8080. Long prompts can need minutes of prefill before the first token, so the engine read timeout is `ENGINE_READ_TIMEOUT_S` (default 3600 s) and a streaming client receives an SSE comment (`: keep-alive`) every 15 s while nothing else arrives, so its own idle timeout does not fire; OpenAI clients ignore comment lines. A non-streaming request that outlives the timeout gets `504` advising `stream=true`.
4b. Vision bridge for models without `mmproj`: an image request to a local text-only model is described by the **vision sidecar** (a small CPU VLM configured as the model folder `vision-sidecar`, default alias `VISION_SIDECAR_ALIAS`, with its `mmproj`) and each `image_url` part is replaced by a text part with the description (native models with `mmproj` are untouched). Image parts may be `data:` URLs or `http(s)` URLs: the wrapper downloads the URL itself (`VISION_URL_MAX_BYTES`, default 10 MiB, `image/*` content type, at most 3 redirects each re-validated, no https->http downgrade, 20 s per read with a 60 s total deadline) and refuses private/loopback targets unless `VISION_ALLOW_PRIVATE_URLS=on`; the model never fetches. Descriptions are cached per image/URL (64), the sidecar starts on first need on the engine network with the same RAM cap, and stops after `ENGINE_IDLE_UNLOAD_S` unused.
5. On completion, the engine slot is released; another request may reuse it or trigger another swap
   Memory guards: the engine container is capped at host RAM minus `ENGINE_RAM_RESERVE_MB`; a newly loaded model must leave at least `ENGINE_VRAM_RESERVE_MB` of VRAM free (else it is stopped and the swap returns 503 saying how much was left); an engine idle for `ENGINE_IDLE_UNLOAD_S` (1 h) is unloaded by the maintenance loop so VRAM and RAM return to the host.

Concurrency is managed by a single `asyncio.Condition` guard — the swap waits for all in-flight requests to drain before stopping the active engine.

## Model autodiscovery

Each model is a folder under `data/models/` containing:

```
data/models/
└── qwen2.5-32b-speed/
    ├── model.gguf
    ├── draft.gguf          # optional (speculative decoding)
    └── config.toml
```

```toml
[model]
alias  = "qwen-32b-speed"   # exposed in /v1/models
engine = "llama-atomic"     # image: ghcr.io/${GH_USER}/llama-<engine>:latest

[args]
ctx_size     = 8192
n_gpu_layers = 99
flash_attn   = true
draft_model  = "draft.gguf"
draft_max    = 16
extra        = ["--cache-type-k", "q3", "--cache-type-v", "q3"]
```

Adding a model = creating a folder + `config.toml`. No code or compose change needed.

### Instruct format and stop sequences

The equivalent of a SillyTavern instruct preset is split in two:

- **Prompt template**: a llama-server flag in `extra`, e.g.
  `"--jinja", "--chat-template", "chatml"` (or `--chat-template-file` with a
  custom Jinja file inside the model folder).
- **Stop sequences**: `[args].stop`, a list of non-empty strings. The wrapper
  merges it into every chat request, after the client's own `stop` and the
  default `<|im_end|>` / `<|endoftext|>`, without duplicates. It is never
  passed to llama-server as a flag. Any other type excludes the model.

Example for a Mistral-Nemo merge that leaks ChatML tags as plain text:

```toml
[args]
extra = ["--jinja", "--chat-template", "chatml"]
stop  = ["<|im_end|>", "<|im_start|>", "</s>", "<|im_end", "</im_end>"]
```

### Context windows and prompt budgets

Every backend advertises its real context window and adapts to it (`ctxlimits.py`):

- **CLI models** (`cli_providers.toml`): `context_length` / `max_output_tokens`
  per model, with provider-level `default_context_length` /
  `default_max_output_tokens` fallbacks. `max_prompt_bytes` stays a transport
  cap only (agy cuts prompts above ~120-160 KB); beyond the derived inline
  budget older turns are spilled to files the agent reads, never dropped.
- **API models** (`api_providers.toml`): window = explicit config, else what
  the upstream's own `/v1/models` reports (refreshed periodically, each
  provider's key sent only to that provider), else a conservative default.
- **Local models**: `ctx_size` from `config.toml`.

A request that clearly cannot fit is rejected up front with HTTP 400
`context_length_exceeded` (API and local routes) instead of failing opaquely
upstream. Requests that fit behave exactly as before.

## Endpoints

| Endpoint | Auth | Description |
|----------|------|-------------|
| `GET /health` | None | Liveness probe |
| `GET /v1/status` | Bearer | Active model and engine |
| `GET /v1/models` | Bearer | List discovered model aliases |
| `POST /v1/chat/completions` | Bearer | OpenAI-compatible inference (streaming + non-streaming) |
| `GET /v1/audio/status` | Bearer | Audio subsystem status, active GPU/CPU containers, and available models |
| `GET /v1/audio/voices` | Bearer | List saved voice cloning references |
| `POST /v1/audio/voices` | Bearer | Create a voice reference (JSON `wav_b64`/`url` or multipart `file`; auto-transcribes if `ref_text` omitted) |
| `GET /v1/audio/voices/{voice_id}/audio` | Bearer | Download a voice reference as 24 kHz mono WAV |
| `DELETE /v1/audio/voices/{voice_id}` | Bearer | Delete a saved voice reference |
| `POST /v1/audio/speech` | Bearer | Synthesize speech (`qwen-tts` on CPU sidecar or `f5-spanish`/`f5-en` on GPU swap) |
| `POST /v1/audio/transcribe` | Bearer | Transcribe audio using the `audio-analyzer` CPU sidecar |
| `POST /v1/audio/compare` | Bearer | Compare reference and generated audio (F0, speaker similarity, optional WER) |

## Environment variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `WRAPPER_API_KEY` | Yes | — | Bearer token for all authenticated endpoints |
| `ALLOW_ANONYMOUS` | No | unset | Set to `true` to skip auth (trusted networks only) |
| `MODELS_DIR` | No | `/models` | Path inside the container where models are mounted |
| `MODELS_HOST_DIR` | Yes | — | Host path mounted into dynamically launched engine containers |
| `PODMAN_URL` | No | `unix:///run/podman/podman.sock` | Podman socket URL |
| `ENGINE_NETWORK` | No | `nuc-infra_ai-isolated-net` | Podman network for engine containers |
| `GH_USER` | Yes | — | GitHub username owning the GHCR images |
| `ENGINE_READ_TIMEOUT_S` | No | `3600` | Read timeout waiting for the engine (long prefill) |
| `ENGINE_RAM_RESERVE_MB` | No | `1024` | RAM kept for other host processes: the engine container runs with `--memory (host MemTotal − reserve)`; `0` disables the cap |
| `ENGINE_VRAM_RESERVE_MB` | No | `128` | After load, free VRAM is measured (nvidia-smi via CDI); a model that leaves less is stopped and the swap answers 503 naming free/reserve MiB; `0` disables the check |
| `ENGINE_IDLE_UNLOAD_S` | No | `3600` | An engine that served no request for this long is stopped by the maintenance loop, freeing its VRAM and RAM; `0` disables it |
| `AUDIO_ENABLED` | No | `on` | Enable `/v1/audio/*` endpoints (`off` returns 503) |
| `AUDIO_DEFAULT_MODEL` | No | `f5-spanish` | Default TTS model for `POST /v1/audio/speech` |
| `AUDIO_DEVICE` | No | `auto` | Default device routing (`auto` sends `qwen-tts` to `cpu` and `f5-*` to `gpu`) |
| `QWEN_TTS_IMAGE` | No | `localhost/qwen-tts:cpu` | Container image for CPU TTS sidecar |
| `F5_TTS_IMAGE` | No | `localhost/f5-tts:gpu` | Container image for GPU TTS engine |
| `AUDIO_ANALYZER_IMAGE` | No | `localhost/audio-analyzer:cpu` | Container image for CPU transcription and comparison sidecar |
| `VOICES_DIR` | No | `~/voices` | Directory storing `<voice_id>/ref.wav` and `meta.json` |
| `AUDIO_IDLE_UNLOAD_S` | No | `900` | Idle timeout (seconds) before stopping audio containers; `0` disables it |
| `AUDIO_URL_MAX_BYTES` | No | `26214400` | Max download size (25 MiB) when creating a voice from `url` |

## Local development

```bash
pip install -r requirements.txt
WRAPPER_API_KEY=dev MODELS_DIR=./data/models GH_USER=hbuddenberg uvicorn main:app --reload
```
