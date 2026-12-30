# cosyvoice — CosyVoice 3 TTS engine

GPU engine container for [FunAudioLLM CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice)
(`Fun-CosyVoice3-0.5B-2512`: multilingual zero-shot / cross-lingual voice cloning and
instruction-controlled style). It exposes the same HTTP contract as `f5-tts/` and
`chatterbox/` so ai-wrapper can swap it on/off the RTX 3060 like any other audio
engine (one GPU engine at a time).

## License

- CosyVoice code: **Apache-2.0**.
- Model weights: see the Hugging Face model card of
  `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`; it states the model is provided for
  academic/research purposes — check the card before any non-research use.

## Model download

Weights are not baked into the image. Download the HF repo and mount it read-only:

```bash
huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
  --local-dir nuc-infra/data/models/cosyvoice
# runtime: -v .../models/cosyvoice:/models/cosyvoice:ro,z
```

The server loads with `AutoModel(model_dir=COSYVOICE_MODEL_DIR)` on the first request.

## HTTP contract (port 8080)

`GET /health` -> `{"status": "ok", "loaded_model": "cosyvoice3" | null}`

`POST /v1/audio/speech` (JSON):

| field | type | default | notes |
|---|---|---|---|
| `input` | str (min 1) | required | text to speak |
| `ref_wav_b64` | str (min 1) | required | base64 reference WAV (voice to clone) |
| `ref_text` | str | `""` | transcript of the reference; non-empty -> `inference_zero_shot`, empty -> `inference_cross_lingual` |
| `language` | str | `"es"` | accepted for contract compatibility; CosyVoice infers language from the text |
| `instruct` | str \| null | `null` | non-empty -> `inference_instruct2` when the model has it, otherwise ignored |
| `speed` | float 0.1–3.0 | `1.0` | passed as `speed=` to the inference call |
| `stream` | bool | `false` | accepted; the server always returns one complete WAV |

Response: `audio/wav` (mono, `model.sample_rate`, 24 kHz for CosyVoice 3) with
headers `X-Audio-Duration-S`, `X-Gen-Time-S`, `X-RTF`.

Errors: `400` bad/empty base64, `422` validation, `503` model not installed /
failed to load, `500` generation failure. Error bodies never include file paths
or stack traces.

Note: upstream CosyVoice 3 examples prefix prompt/instruct text with
`You are a helpful assistant.<|endofprompt|>`. The server passes `ref_text` and
`instruct` verbatim, so callers (ai-wrapper) are responsible for that format.

## Environment

| var | default |
|---|---|
| `COSYVOICE_MODEL_DIR` | `/models/cosyvoice` |
| `COSYVOICE_DEVICE` | `cuda` if available, else `cpu` (`cpu` hides CUDA from AutoModel) |

## Tests

Stubbed `torch` / `cosyvoice` modules, no GPU or weights needed:

```bash
podman run --rm -v "$PWD":/w:z -w /w/cosyvoice docker.io/library/python:3.12-slim \
  sh -c "pip -q install fastapi httpx pydantic pytest uvicorn soundfile numpy; python -m pytest -q tests/"
```
