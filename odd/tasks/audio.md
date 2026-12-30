# Hitos: visión, generación de audio, clonación de voz

Tres hitos separados del aparato local (RTX 3060 12 GiB, 16 GiB RAM, uCore).
H1 **Visión** está cerrado y publicado (release v2.6.0). H2 **Generación de audio**
y H3 **Clonación de voz** son hitos aparte, con base tecnológica común.

## Specs
- S1: "Dejalo como un hito al igual que la generacion de audio y clonacion de audio como otrohito aparte, me gustaria sabet como y con cual partimos..."
- S2: "quiero hacer un apartado para agregar vision, y ademas permitir generar imagenes ... pero primeor partamos con vision para modelos que no lo tengan..."
- S3 (visión, cerrado): visión nativa por mmproj en CPU para Qwen3.8-27B / Qwen3.6-27B / 3.6-35B-A3B; sidecar `vision-sidecar` (Qwen3.5-2B Q4_K_M + mmproj-F16, CPU) que describe imágenes para modelos sin mmproj; descarga de imágenes por `http(s)` URL con guardas SSRF; release v2.6.0.

## Hitos
- **H1 Visión — HECHO (v2.6.0)**: mmproj nativo en CPU, sidecar para modelos sin visión, URL fetch con guardas. Prueba en vivo: lfm2.5-8b-agent vio imagen por sidecar; broker.

- **H2 / H3 Audio & Voice Cloning (priorizado: clonación primero)** — Arquitectura unificada:
  - **Motores**: `qwen-tts` (`qwentts.cpp` + `Qwen3-TTS-12Hz-1.7B-Base` Q4_K_M 1.14 GiB + tokenizer 12Hz, CPU-first, Apache-2.0) y `f5-tts` (`f5-spanish` `jpgallegoar/F5-Spanish` + `f5-en` `SWivid/F5-TTS`, GPU swap en RTX 3060 con `_swapping`).
  - **Análisis CPU (0 VRAM)**: `faster-whisper` (`base`/`small` int8) para auto-transcripción editable de `ref_text` y WER; speaker similarity (cosine ONNX) + contorno F0 (semitonos) + RTF.
  - **API `ai-wrapper`**: `POST/GET/DELETE /v1/audio/voices`, `POST /v1/audio/speech` (`model`, `voice`, `input`, `device=auto|cpu|gpu`), `GET /v1/audio/status`, guardado en `~/voices/`.
  - **UI `gpu-viz`** (worktree `feat/gpu-viz-audio` en `/var/home/hbuddenberg/developments/.worktrees/gpu-viz-audio`): vista `Voz` mobile-first (grabar/subir/URL, `ref_text` editable, controles por motor, métricas timbre/F0/WER/RTF, comparador A/B).

## Tasks
- H1 (S1,S2,S3): visión — cerrado; release v2.6.0
- [x] A1-T1: compilar `qwentts.cpp` (CPU), bajar `Qwen3-TTS-12Hz-1.7B-Base` Q4 + tokenizer 12Hz y probar clonación en español latino (latencia/RTF/calidad) — inline (`7.92 s` audio en `68.4 s`, RTF `8.64x` en i3-8109U)
- [x] A1-T2: preparar entorno `F5-Spanish` (`jpgallegoar/F5-Spanish`) + `F5-TTS` (`f5-en`) en GPU (con LLM bajado) y probar la misma muestra y frase — inline (`5.35 s` audio en `3.97 s`, RTF `0.74x` CLI; `0.628x` HTTP)
- [x] A2-T1: imagen `qwen-tts`, `f5-tts` y `audio-analyzer` + endpoint `/v1/audio/*` en `ai-wrapper` (sidecar CPU + swap GPU + guardas RAM/VRAM + `faster-whisper`/similitud/F0) + tests — inline (`331 passed` en `ai-wrapper`)
- [x] A3-T1: vista `Voz` en `gpu-viz` (worktree `feat/gpu-viz-audio`: `server.py` + `static/index.html` + tests, zero-build, mobile HTTPS/fallback) — inline (`2549 passed, 31 skipped` en `gpu-viz`)

## Log
- L1: User: "Dejalo como un hito al igual que la generacion de audio y clonacion de audio como otrohito aparte, me gustaria sabet como y con cual partimos..." (2026-12-28).
- L2: Host facts: ComfyUI instalado solo con checkpoints de imagen (Illustrious); sin nodos/modelos de audio. Disco ~63 GiB libres. VRAM 12 GiB (los LLM densos la llenan; el sidecar CPU no la usa). RAM 16 GiB.
- L3: Candidatos TTS/clonación elegidos por familia Qwen (misma que los LLMs) y licencia Apache-2.0: Qwen3-TTS-12Hz GGUF de Serveurperso para qwentts.cpp (CPU/CUDA/Metal). Tablas de tamaños: 0.6B CustomVoice Q4 0.56 GiB, 0.6B Base Q4 0.59, 1.7B CustomVoice Q4 1.10, 1.7B Base Q4 1.14, 1.7B VoiceDesign.
- L4: Punto de partida propuesto: H2 con 0.6B CustomVoice (CPU, rápido) → integrar `/v1/audio/speech`; H3 después con 1.7B Base (clonado de 3 s).
- L5: User (2026-12-29): Prioriza clonación primero, quiere `Qwen3-TTS`, `F5-Spanish` + `f5-en` en GPU swap, CPU/GPU flag, auto-transcripción editable (`ref_text`), medición de timbre/entonación y vista web móvil en `gpu-viz` (worktree nuevo `feat/gpu-viz-audio`). Aprobó el plan ("Si").
