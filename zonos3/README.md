# zonos3 — ZONOS3-Mini (Zyphra) GPU engine container

Local HTTP TTS sidecar for **ZONOS3-Mini** (`Zyphra/ZONOS3-Mini`, **Apache-2.0**):
~800M total / ~100M active parameters (latent MoE), 43 languages (Spanish included),
44.1 kHz output, up to 10 minutes per generation, voice cloning from a reference clip
(up to 60 s) or 27 shipped preset voices.

Same contract as the other audio engines (`f5-tts`, `chatterbox`, `cosyvoice`, `fish-tts`).

## Download the model (host)

```bash
huggingface-cli download Zyphra/ZONOS3-Mini --local-dir ~/models/zonos3
```

The container mounts `~/models` at `/models` (read-only) and reads `/models/zonos3`:
processor files, weights (`transformers` format) and `voices/<Name>.safetensors`
for the preset voices.

## HTTP contract

- `GET /health` → `{"status": "ok", "loaded_model": "zonos3-mini" | null}`
- `POST /v1/audio/speech` (JSON):

| Field | Type | Notes |
|---|---|---|
| `input` | string (required) | text to synthesize |
| `ref_wav_b64` | string | base64 WAV of the reference clip (clone mode) |
| `voice` | string? | preset name under `/models/zonos3/voices/<voice>.safetensors` |
| `language` | string | ISO-639-1, default `en` (43 supported, e.g. `es`) |
| `ref_text` | string | accepted, unused |
| `instruct` | string? | accepted, unused |
| `speed` | float | accepted, unused |
| `seed` | int? | optional `torch.manual_seed` |

Exactly one of `ref_wav_b64` or `voice` is required (otherwise 400).
Response: `audio/wav` (44.1 kHz mono) with headers
`X-Audio-Duration-S`, `X-Gen-Time-S`, `X-RTF`.

Errors: 400 invalid/empty base64 or language, 422 empty input, 404 unknown preset
voice, 500 `Speech generation failed`, 503 `ZONOS3 model is not installed` /
`ZONOS3 model failed to load` (never leaks paths).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ZONOS3_MODEL_DIR` | `/models/zonos3` | local model dir |
| `ZONOS3_DEVICE` | `cuda` if available else `cpu` | inference device |

## Runtime dependencies

`transformers` from source (`git+https://github.com/huggingface/transformers.git`),
`zyphra-textnorm` (text normalization per language), `safetensors`, `soundfile`,
CUDA torch (`cu124`).

## Tests

```bash
cd /var/home/hbuddenberg/developments/llama-cpp \
 && podman run --rm -v "$PWD":/w:z -w /w/zonos3 docker.io/library/python:3.12-slim \
    sh -c "pip -q install fastapi httpx pydantic pytest uvicorn soundfile numpy 2>&1 | tail -n 0; python -m pytest -q tests/"
```
