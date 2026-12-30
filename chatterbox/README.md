# chatterbox — Chatterbox Multilingual TTS engine

GPU engine container for [Resemble AI Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox)
(23 languages, zero-shot voice cloning from a reference clip). It exposes the same
HTTP contract as `f5-tts/` so ai-wrapper can swap it on/off the RTX 3060 like any
other audio engine (one GPU engine at a time).

## License and watermark

- Chatterbox code and weights: **MIT**.
- Every generated clip carries Resemble AI's **Perth** (`resemble-perth`)
  imperceptible neural watermark. It is applied inside the package and cannot be
  disabled from this server. Treat all output as watermarked.

## Model download

Weights are not baked into the image. Download the `ResembleAI/chatterbox` HF repo
(the multilingual files `ve.pt`, `t3_mtl23ls_v2.safetensors`, `s3gen.pt`,
`grapheme_mtl_merged_expanded_v1.json`, `conds.pt`, `Cangjie5_TC.json` live there)
and mount it read-only:

```bash
huggingface-cli download ResembleAI/chatterbox \
  --local-dir nuc-infra/data/models/chatterbox
# runtime: -v .../models/chatterbox:/models/chatterbox:ro,z
```

The server loads with `ChatterboxMultilingualTTS.from_local(CHATTERBOX_MODEL_DIR, device)`
(no network access at runtime).

## HTTP contract (port 8080)

`GET /health` -> `{"status": "ok", "loaded_model": "chatterbox-multilingual" | null}`

`POST /v1/audio/speech` (JSON):

| field | type | default | notes |
|---|---|---|---|
| `input` | str (min 1) | required | text to speak |
| `ref_wav_b64` | str (min 1) | required | base64 reference WAV (voice to clone) |
| `ref_text` | str | `""` | accepted for contract compatibility; unused |
| `language` | str | `"es"` | ISO code -> `language_id`; regional tags like `es-MX` map to `es` |
| `exaggeration` | float 0–2 | `0.5` | emotion intensity |
| `cfg_weight` | float 0–1 | `0.5` | CFG / pacing |
| `temperature` | float (0,2] | `0.8` | sampling temperature |
| `speed` | float (0.1,3] | `1.0` | accepted for compatibility; **ignored** (Chatterbox has no speed arg) |

Response: `audio/wav` (24 kHz mono) with headers `X-Audio-Duration-S`,
`X-Gen-Time-S`, `X-RTF`.

Errors: `400` bad base64 / unsupported language, `422` validation,
`503` model not installed / failed to load, `500` generation failure.
Error bodies never include file paths or stack traces.

## Environment

| var | default |
|---|---|
| `CHATTERBOX_MODEL_DIR` | `/models/chatterbox` |
| `CHATTERBOX_DEVICE` | `cuda` if available, else `cpu` |

## Tests

```bash
podman run --rm -v "$PWD":/w:z -w /w/chatterbox docker.io/library/python:3.12-slim \
  sh -c "pip -q install fastapi httpx pydantic pytest uvicorn soundfile numpy; python -m pytest -q tests/"
```
