# Plan: Voz en vivo (RT) + Entrenador RVC y TTS/CosyVoice

Hardware objetivo: NVIDIA GeForce RTX 3060 (12 GiB VRAM), Intel Core i3-8109U (4 threads), 15 GiB RAM.
Regla de VRAM: tanto RT como entrenamiento corren en GPU haciendo swap (descargando LLM/ComfyUI activos si ocupan VRAM) y liberan por inactividad.

## Specs
- S1 (Voz en vivo RT): Modo `🎙 Voz en vivo (RT)` en `#v-voz` (`gpu-vis`), con selector `Seed-VC (Zero-shot · ~300 ms)` y `RVC v2 (Entrenado · ~120 ms)`.
- S2 (Preservación de entonación e ironía): `Seed-VC` con `f0_condition=true` + `FCPE` + chunks 200–300 ms (overlap 80–120 ms); `RVC v2` con `FCPE`/`RMVPE` + `protect ~0.33`.
- S3 (Streaming WebSocket): Navegador `AudioWorklet` (16 kHz mono PCM) → `/api/audio/live` (proxy WS en `gpu-vis/server.py`) → `/v1/audio/live` (`ai-wrapper`) → contenedor RT.
- S4 (Controles RT): `Iniciar / Detener`, latencia en ms, `Pitch (semitonos)`, `Pasos` (Seed-VC) / `Index rate` (RVC), aviso de usar auriculares y acceso directo `🎓 Entrenar personaje`.
- S5 (Entrenador RVC v2 — Voz→Voz): Desde `Biblioteca` (por personaje) o acceso en RT. Toma audios Originales del personaje (sin requerir texto; recomienda 3–10 min limpios y variados), preprocesa (VAD + `RMVPE` + `ContentVec`), entrena en RTX 3060 (~5–15 min) con progreso en vivo (época, pérdida, ETA) y guarda `.pth` + `.index` en el personaje (`RVC listo`).
- S6 (Entrenador TTS / CosyVoice — Texto→Voz): Selector de tipo de entrenamiento en el mismo panel `🎓 Entrenador`: `CosyVoice 3 (LoRA / Speaker)` o `F5-TTS (LoRA)`. Usa pares `(audio + ref_text)` verificados de los Originales/Clones del personaje para adaptar pronunciación/acento/timbre al leer guiones escritos; guarda el adapter en la carpeta del personaje y lo expone automáticamente al elegir `CosyVoice 3` / `F5-TTS` en `Estudio`.
- S7 (Verificación): Tests en `ai-wrapper` y `gpu-vis`, más E2E de WebSocket RT y flujo de job async de entrenamiento.
- S8 (Fase 4 — Entrenador Qwen3-TTS): SFT/LoRA sobre `Qwen3-TTS-1.7B-Base` en PyTorch (`batch=1` + `gradient_checkpointing` para entrar en `12 GiB` VRAM) con pares `(audio + ref_text)` del personaje, más exportación a GGUF (o carga directa en `qwen-tts:cuda`) para usarlo desde `Estudio`.

## Tasks (por fases)
### Fase 1 — Voz en vivo Zero-shot (`Seed-VC`)
- [x] RT1: Contenedor `llama-cpp/seed-vc/` (`localhost/seed-vc:gpu`, `f0_condition=true`, `FCPE`, WebSocket `/ws/live` + `/health`)
- [x] RT2: Router WebSocket `/v1/audio/live` + gestión de contenedor y GPU swap en `ai-wrapper`
- [x] RT3: Proxy WebSocket `/api/audio/live` en `gpu-vis/server.py` + UI `Voz en vivo (RT)` (`AudioWorklet`) en `gpu-vis/static/index.html`

### Fase 2 — `RVC v2` en vivo + Modo Entrenador RVC
- [x] RT4: Inferencia RT `RVC v2` (`FCPE` + `protect`) + pipeline de entrenamiento async (`POST /v1/audio/train` + `GET /v1/audio/train/{job_id}`) en contenedor `voice-train:gpu` / `rvc`
- [x] RT5: UI `🎓 Entrenador` en `Biblioteca` (progreso por época/ETA, selección de audios del personaje, badge `RVC listo` y uso directo en `Voz en vivo (RT)`)

### Fase 3 — Entrenador TTS (`CosyVoice 3` / `F5-TTS` LoRA)
- [x] RT6: Soporte de fine-tuning LoRA con pares `(audio + ref_text)` en `cosyvoice` / `f5-tts` bajo el mismo `POST /v1/audio/train`, guardando adapter por personaje y activándolo en `Estudio`

### Fase 4 — Entrenador `Qwen3-TTS` (PyTorch SFT/LoRA + exportación)
- [x] RT7: Fine-tuning SFT/LoRA de `Qwen3-TTS-1.7B-Base` en PyTorch (`12 GiB` VRAM) + exportación a GGUF/adapter por personaje para usarlo desde `Estudio`

## Log
- L1 (2026-12-31): "En vivo estaria bien... me gusat ambas opciones por lo qe quiero que lo revises... y me indiques com implementarlo bajo este front que estamos desarrollando todo en 1 y agregarle el modo de entrenador"
- L2 (2026-12-31): "si, pero me gustaria que fuera capas de entender mi entonacion... si uso un tono ironico que lo pueda hacer..."
- L3 (2026-12-31): "OK si la idea es esta y ademas de poder entregar para RVC y TTS /cosy hagamoslo genera un plan"
- L4 (2026-12-31): "OK agregalo como 4to paso" (Fase 4: Qwen3-TTS SFT/LoRA + exportación)
