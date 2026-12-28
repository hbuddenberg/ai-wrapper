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

- **H2 Generación de audio (TTS)** — arrancar con **Qwen3-TTS-12Hz 0.6B CustomVoice (Q4_K_M, 0.56 GiB) + qwen-tokenizer-12hz** sobre `qwentts.cpp` (GGUF, CPU/CUDA, Apache-2.0, 10 idiomas incluido español, 24 kHz mono, streaming). Voces preset del CustomVoice; VoiceDesign (1.7B-VoiceDesign) por descripción de voz. Ingesta: imagen propia `qwen-tts` (Dockerfile + CI como los engines), sidecar CPU sin VRAM (patrón del vision sidecar), API OpenAI-compatible `POST /v1/audio/speech` en ai-wrapper (model/voice/input → wav; `response_format` wav). Medir más adelante 1.7B-CustomVoice (Q4 1.10 GiB) si 0.6B no alcanza.

- **H3 Clonación de voz** — **Qwen3-TTS-12Hz 1.7B Base (Q4_K_M 1.14 GiB)** + tokenizer 12Hz (clonado rápido desde ~3 s de audio de referencia, 10 idiomas). API: `POST /v1/audio/voices` (sube sample + transcripción opcional → voice_id guardado en `~/voices/`), luego `POST /v1/audio/speech` con `voice=<voice_id>`. 1.7B puede correr en CPU (más lento) o en GPU vía swap on-demand con las guardas de memoria; VoiceDesign/CustomVoice quedan en el mismo sidecar.

## Tasks
- H1 (S1,S2,S3): visión — cerrado; release v2.6.0
- [ ] H2-T1: build `qwen-tts` (qwentts.cpp) en imagen ghcr con Dockerfile + CI, igual patrón que llama-* — route inline
- [ ] H2-T2: bajar Qwen3-TTS GGUFs 0.6B CustomVoice Q4 + tokenizer 12Hz; probar en español (latencia, calidad) — inline
- [ ] H2-T3: endpoint `/v1/audio/speech` en ai-wrapper con bridge al sidecar audio (arranque on-demand, RAM cap, idle unload) + tests — inline
- [ ] H3-T1: bajar 1.7B-Base + tokenizer; `POST /v1/audio/voices` y clones desde sample de 3 s; probar — inline
- [ ] H3-T2: integrar idioma es y elección CPU vs GPU (swap) con guardas — inline

## Log
- L1: User: "Dejalo como un hito al igual que la generacion de audio y clonacion de audio como otrohito aparte, me gustaria sabet como y con cual partimos..." (2026-12-28).
- L2: Host facts: ComfyUI instalado solo con checkpoints de imagen (Illustrious); sin nodos/modelos de audio. Disco ~63 GiB libres. VRAM 12 GiB (los LLM densos la llenan; el sidecar CPU no la usa). RAM 16 GiB.
- L3: Candidatos TTS/clonación elegidos por familia Qwen (misma que los LLMs) y licencia Apache-2.0: Qwen3-TTS-12Hz GGUF de Serveurperso para qwentts.cpp (CPU/CUDA/Metal). Tablas de tamaños: 0.6B CustomVoice Q4 0.56 GiB, 0.6B Base Q4 0.59, 1.7B CustomVoice Q4 1.10, 1.7B Base Q4 1.14, 1.7B VoiceDesign.
- L4: Punto de partida propuesto: H2 con 0.6B CustomVoice (CPU, rápido) → integrar `/v1/audio/speech`; H3 después con 1.7B Base (clonado de 3 s).
