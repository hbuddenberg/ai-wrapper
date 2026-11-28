# Feature: CLI-backed Proxy Models (Antigravity y Claude Code) en ai-wrapper
Branch: main
Status: done

## Specs

- **S1 — Catálogo declarativo en `/v1/models`**: Agregar configuración declarativa (`ai-wrapper/cli_providers.toml`) para registrar:
  - Antigravity CLI (`agy`, binario `/var/home/hbuddenberg/.local/bin/agy` o vía `$PATH`):
    - `gemini-4-hydrogen-high` (`context_length`: 1048576)
    - `gemini-4-hydrogen-xhigh` (`context_length`: 1048576)
    - `gemini-4-hydrogen-medium` (`context_length`: 1048576)
    - `gemini-4-hydrogen-low` (`context_length`: 1048576)
    - `gemini-3.8-flash-high` (`context_length`: 1048576)
    - `gemini-3.8-flash-medium` (`context_length`: 1048576)
    - `gemini-3.8-flash-low` (`context_length`: 1048576)
    - `claude-sonnet-4-6` (`context_length`: 200000)
    - `claude-opus-4-6-thinking` (`context_length`: 200000)
    - `gpt-oss-120b-medium` (`context_length`: 131072)
  - Claude Code CLI (`claude`, binario `/var/home/hbuddenberg/.local/bin/claude` o vía `$PATH`):
    - `claude-3-7-sonnet` (`context_length`: 200000)
    - `claude-3-5-sonnet` (`context_length`: 200000)
    - `claude-3-5-haiku` (`context_length`: 200000)
  - Exponer estos modelos en `/v1/models` (junto a los modelos GGUF locales sin romperlos) incluyendo `context_length`.
- **S2 — Conversión del historial de mensajes**: En `POST /v1/chat/completions`, convertir `messages: [{"role": "system|user|assistant", "content": "..."}]` en un prompt consolidado legible para el CLI:
  - Si existe un `system` message, anteponer `[System Instructions]\n...\n\n`.
  - Para mensajes multi-turno: formatear `[User]: ...\n[Assistant]: ...\n[User]: ...`.
- **S3 — Invocación de CLI y concurrencia**:
  - Para `agy`: `agy -p "<prompt_formateado>" --model "<model_id>" --dangerously-skip-permissions --print-timeout 300s` (si el prompt excede 4000 caracteres, pasarlo por stdin usando `--input-format text` con `-p`).
  - Para `claude`: `claude -p "<prompt_formateado>" --model "<model_id>" --dangerously-skip-permissions` (si excede 4000 caracteres, pasarlo por stdin usando `--input-format text` con `-p`).
  - Control de concurrencia: limitar a 1 o 2 ejecuciones concurrentes por CLI (`asyncio.Semaphore(2)` por proveedor) para evitar colisiones en los archivos de sesión locales, sin tocar el lock/GPU de `llama-engine`.
- **S4 — Respuesta OpenAI-compatible (JSON y SSE streaming)**:
  - Non-streaming: devolver `{"id": "chatcmpl-<uuid>", "object": "chat.completion", "created": <ts>, "model": "<model_id>", "choices": [{"index": 0, "message": {"role": "assistant", "content": "<salida_del_cli>"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}`.
  - Streaming (`"stream": true`): emitir chunks SSE (`data: {"id": ..., "object": "chat.completion.chunk", "created": ..., "model": "<model_id>", "choices": [{"index": 0, "delta": {"content": "..."}, "finish_reason": null}]}\n\n`) a medida que el CLI escribe en stdout, y terminar con chunk `finish_reason: "stop"` + `data: [DONE]\n\n`.
- **S5 — Entorno Podman y despliegue**:
  - Incluir `cli_providers.toml` en `ai-wrapper/Dockerfile`.
  - Actualizar `nuc-infra/podman-compose.yml` para montar los binarios oficiales locales (`agy`, `claude`) y sus directorios de configuración/OAuth (`~/.gemini/antigravity-cli/`, `~/.claude/`, `~/.claude.json`) en el contenedor `ai-wrapper`, manteniendo intactas las reglas de puertos (`5128` para `ai-wrapper`, `5120` para `odysseus`).

## Tasks

- [x] **T1** (`S1`, `S2`, `S3`, `S4`): Crear `ai-wrapper/cli_providers.toml`, implementar soporte CLI-backed proxy en `ai-wrapper/main.py` y agregar tests unitarios en `ai-wrapper/tests/test_cli_providers.py` | route: inline (fallback tras fallo de `gentle-ai-worker`) | commit: pending
- [x] **T2** (`S5`): Actualizar `ai-wrapper/Dockerfile` y `nuc-infra/podman-compose.yml` para incluir `cli_providers.toml` y montar binarios/credenciales en el contenedor | route: inline | commit: pending
- [x] **T3** (`S1`-`S5`): Verificar tests (`pytest`: 51 passed), build de imagen `ghcr.io/hbuddenberg/llama-cpp/ai-wrapper:latest` y smoke test de `agy`/`claude` dentro del contenedor (`gentle-ai-verify` no disponible) | route: inline | commit: pending

## Log

- **L1**: Requerimiento: Soporte para CLI-backed Proxy Models (Antigravity y Claude Code) en ai-wrapper (catálogo declarativo `cli_providers.toml`, 10 modelos `agy` + 3 modelos `claude`, formateo `[System Instructions]` y `[User]:`/`[Assistant]:`, invocación `agy -p ... --model ... --dangerously-skip-permissions --print-timeout 300s` con stdin/`--input-format text` si >4000 chars y `claude -p ... --model ... --dangerously-skip-permissions`, respuesta OpenAI JSON y SSE streaming, control de concurrencia 1-2 por CLI, montaje de binarios y credenciales en Podman).
