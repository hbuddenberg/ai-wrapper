# fish-tts — Fish Speech / OpenAudio TTS engine

GPU engine container for [Fish Speech / OpenAudio](https://github.com/fishaudio/fish-speech)
(multilingual, zero-shot voice cloning from a reference clip + its transcript).
It exposes the same HTTP contract as `f5-tts/` and `chatterbox/` so ai-wrapper can
swap it on/off the RTX 3060 like any other audio engine (one GPU engine at a time).

## ⚠️ License — non-commercial only

- **Fish Audio S2-Pro**: Fish Audio research license — **non-commercial use only**.
- **OpenAudio S1-mini**: **CC-BY-NC-SA-4.0** — non-commercial, attribution, share-alike.
- The fish-speech code is licensed separately (see the upstream repo); the
  **weights** restrict usage. Do not use generated audio commercially.

## ⚠️ VRAM — pick the model that fits

| model | params | VRAM | fits RTX 3060 12 GB? |
|---|---|---|---|
| Fish Audio **S2-Pro** | large | **>= 24 GB** | **No** — do not deploy on this host |
| **OpenAudio S1-mini** | 0.5B | ~4 GB (fp16) | Yes (default target) |

The server always loads in `torch.float16` with `compile=False`.

## Model download

Weights are not baked into the image. Download into the model folder and mount it
read-only at `/models/fish-tts`:

```bash
# default / recommended for the RTX 3060
huggingface-cli download fishaudio/openaudio-s1-mini \
  --local-dir nuc-infra/data/models/fish-tts
# (gated repo: accept the license on Hugging Face and `huggingface-cli login` first)

# S2-Pro (only on a >= 24 GB GPU; not this host)
# huggingface-cli download fishaudio/s2-pro --local-dir nuc-infra/data/models/fish-tts

# runtime: -v .../models/fish-tts:/models/fish-tts:ro,z
```

The folder must contain the text2semantic checkpoint (`model.pth`, `config.json`,
tokenizer files) and the DAC decoder `codec.pth`. Missing folder or `codec.pth`
returns `503`.

## Runtime (fish_speech API used)

```python
from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.utils.schema import ServeTTSRequest, ServeReferenceAudio

llama_queue = launch_thread_safe_queue(checkpoint_path=MODEL_DIR, device=dev,
                                       precision=torch.float16, compile=False)
decoder = load_decoder_model(config_name="modded_dac_vq",
                             checkpoint_path=f"{MODEL_DIR}/codec.pth", device=dev)
engine = TTSInferenceEngine(llama_queue=llama_queue, decoder_model=decoder,
                            precision=torch.float16, compile=False)
```

`engine.inference(ServeTTSRequest(..., streaming=False))` yields results with
`code` in `header|segment|final|error`; the server uses the `final` audio
(`(sample_rate, ndarray)`), falling back to concatenated `segment` chunks.
If `fish_speech` cannot be imported, `/health` still answers and speech returns `503`.

## HTTP contract (port 8080)

`GET /health` -> `{"status": "ok", "loaded_model": "openaudio-s1-mini" | null}`

`POST /v1/audio/speech` (JSON):

| field | type | default | notes |
|---|---|---|---|
| `input` | str (min 1) | required | text to speak |
| `ref_wav_b64` | str (min 1) | required | base64 reference WAV (voice to clone) |
| `ref_text` | str | `""` | transcript of the reference; **required for cloning** — if empty, no reference is sent and Fish uses a default voice |
| `language` | str | `"es"` | accepted for compatibility; Fish auto-detects language |
| `instruct` | str \| null | `null` | accepted for compatibility; unused |
| `speed` | float 0.1–3 | `1.0` | accepted for compatibility; **ignored** |

Fixed sampling: `max_new_tokens=1024`, `chunk_length=200`, `top_p=0.8`,
`repetition_penalty=1.1`, `temperature=0.8`.

Response: `audio/wav` mono (sample rate from the model, 44.1 kHz for S1-mini)
with headers `X-Audio-Duration-S`, `X-Gen-Time-S`, `X-RTF`.

Errors: `400` bad base64 / empty / non-audio reference, `422` validation,
`503` engine unavailable / model not installed / failed to load, `500` generation
failure. Error bodies never include file paths or stack traces.

## Environment

| var | default |
|---|---|
| `FISH_MODEL_DIR` | `/models/fish-tts` |
| `FISH_DEVICE` | `cuda` if available, else `cpu` |
| `FISH_MODEL_NAME` | `openaudio-s1-mini` (reported by `/health`) |
| `FISH_DECODER_CONFIG` | `modded_dac_vq` |
| `FISH_DECODER_CKPT` | `codec.pth` (relative to `FISH_MODEL_DIR`) |

## Tests

```bash
podman run --rm -v "$PWD":/w:z -w /w/fish-tts docker.io/library/python:3.12-slim \
  sh -c "pip -q install fastapi httpx pydantic pytest uvicorn soundfile numpy; python -m pytest -q tests/"
```
