# Workbench de audio (basado en Local TTS Studio, multi-motor)

Base de la vista `Voz` en el código fuente de `sammy995/Local-TTS-Studio` (MIT)
como estación de trabajo de audio, con los 4 motores candidatos conviviendo bajo
swap on-demand en la RTX 3060 (12 GiB) y sidecars CPU.

## Specs
- S1: "al finalizar queiro que te bases en Local tts studio para usarlo como estaciond e trabajo... me exlpico mejor, basate en su codigo fuente para nuestra vista de audio y ahi poder desplegar las opciones mencionadas... entre esas me gusta la idea de tener los 4 aprtados aca mencionados... buscar una forma y alternativa de hacerlos convivir a todos juntos jjuntos"
- S2: "https://github.com/sammy995/Local-TTS-Studio"
- S3 (motores a hacer convivir): Qwen3-TTS 1.7B-Base, Chatterbox Multilingual (V3 / es-mx-latam), Fish Audio S2-Pro (OpenAudio), CosyVoice 3 (0.5B).
- S4 (patrón de UI de Local-TTS-Studio): 4 apartados — Custom Voice / Voice Design / Voice Clone / Podcast Mode; UI zero-build servida por el backend; proveedor con `capabilities` (`custom_voice`, `voice_design`, `voice_clone`); estado de sistema/GPU; reproductor de resultado.
- S5 (reglas del aparato que siguen vigentes): un solo motor en GPU por vez con swap on-demand (`_guard`/`_swapping`/`active_alias`), CPU sidecar para modelos livianos, `VOICES_DIR` persistente, `whisper small` para transcripción, métricas timbre/F0/WER/RTF y A/B (no están en Local TTS Studio; las diseñamos nosotros).

## Tasks
- [x] W1: analizar `sammy995/Local-TTS-Studio` (stack, archivos, motores, caps, licencia MIT, qué espejar y qué evitar) — `gentle-ai-explore` (task `myasdyh7-4-7306`)
- [x] W2: contrato multi-motor en `ai-wrapper` (perfil de motor con `capabilities`, cola/lock, swap GPU, tolerancia a fallos y tope de generación) — `GET /v1/audio/engines`, validación de modo, `_engine_locks` por motor (`tests/test_audio.py`: `26 passed`)
- [x] W3: contenedores/adaptadores para Chatterbox Multilingual, Fish/OpenAudio y CosyVoice 3 (+ perfiles de descarga y catálogo unificado) — `chatterbox/` (`3907cea`), `cosyvoice/` (`46b4443`), `fish-tts/` (`a8d715f`), cableado en `ai-wrapper` (`c977c09`, `tests/test_audio.py`: `33 passed`); falta construir imágenes y descargar modelos (W6)
- [ ] W4: rediseñar la vista `Voz` (`gpu-vis/static/index.html`) con el patrón de Local TTS Studio (4 apartados, controles según capacidades, estado del motor, cola/etapa, librería, A/B, métricas)
- [ ] W5: imagen `qwen-tts:cuda` (qwentts.cpp `buildcuda.sh`) con swap GPU y fallback CPU
- [ ] W6: verificación E2E por motor (timbre, WER, F0, RTF) y prueba de convivencia de los 4 motores

## Log
- L1 (2026-12-30): Usuario pide basar la vista de audio en Local TTS Studio y hacer convivir los 4 motores: "al finalizar queiro que te bases en Local tts studio para usarlo como estaciond e trabajo... me exlpico mejor, basate en su codigo fuente para nuestra vista de audio y ahi poder desplegar las opciones mencionadas... entre esas me gusta la idea de tener los 4 aprtados aca mencionados... buscar una forma y alternativa de hacerlos convivir a todos juntos jjuntos"
- L2 (2026-12-30): Usuario entrega repo exacto: https://github.com/sammy995/Local-TTS-Studio
- L3 (2026-12-30): Informe de exploración: MIT, backend FastAPI+uvicorn, UI zero-build `simple-ui.html` (3845 líneas), 4 pestañas (Custom Voice / Voice Design / Voice Clone / Podcast Mode), protocolo `TTSProvider` con `capabilities` + registro, `ModelManager` con hasta 3 modelos Qwen (sin lock/cola, progreso SSE falso). `Local TTS Studio` solo soporta Qwen3-TTS hoy; Piper/Kokoro/XTTS/A-B están abiertos en su README.
- L4 (2026-12-30): Alternativas evaluadas: Qwen3-TTS 1.7B (Apache-2.0, GGUF Q8 ~2.5–3.5 GB, CUDA soportado por qwentts.cpp), Chatterbox Multilingual V3 (MIT, ~3.5–5.5 GB, marca de agua Perth, repo sin mantenimiento), Fish S2-Pro (Research, ≥24 GB, descartado en 12 GB), CosyVoice 3 (Apache-2.0, 1.6–3.2 GB est., stack Python pesado). XTTS-v2 no comercial.
- L5 (2026-12-30): Corregido error de Qwen en vivo: `device=gpu` rechazado con 400 + UI deshabilita GPU; `max_new_tokens` acotado por pedido; `ref_text` de `Chica_Youtube_Miriam_Petricor` restaurado a Whisper `small` (261 chars); verificado 47.7 s en CPU.
- L6 (2026-12-30): W2 implementado por `gentle-ai-worker` (task `myasgse4-5-g5ug`): `AUDIO_ENGINE_PROFILES` (qwen-tts, f5-tts, chatterbox, fish-openaudio, cosyvoice), `GET /v1/audio/engines`, validación de `mode` contra `capabilities`, lock por motor en la ruta GPU. `tests/test_audio.py`: 26 passed. Pendiente cablear contenedores de los motores nuevos (W3).
- L7 (2026-12-30): W3 completo en código: `chatterbox/` (MIT, Perth watermark, `ChatterboxMultilingualTTS.from_local`), `cosyvoice/` (Apache-2.0, `AutoModel` + `inference_zero_shot`/`inference_cross_lingual`/`inference_instruct2`), `fish-tts/` (fish_speech `TTSInferenceEngine`, licencia research/CC-BY-NC-SA y ≥24 GB para S2-Pro). Todos con contrato `/health` + `/v1/audio/speech` (WAV + `X-Audio-Duration-S`/`X-Gen-Time-S`/`X-RTF`); tests con mocks: 7 + 12 + 13. Cableado en `ai-wrapper/audio.py` (`AUDIO_MODELS`, `ENGINE_MODEL_DIRS`, device gpu-only, payload por motor, lock) con 33 tests. Imágenes Docker aún no construidas.
