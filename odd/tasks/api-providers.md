# API-backed providers (z.ai coding plan) + compaction fallback chain

User request (verbatim, 2026-12-06): "que pasa en caso de fallback cuando el gemini no tenga cuota disponible podemos dejar varios modelos en fallback? podrias agregar en ese caso tambien z.ai coding plan como otro grupo de llm disponibles en ai-wrapper? cosa de tener primero los mejores motores compactando (segun el max del modelo actual) que use el proveedor ej. claude opus, agy gemini y zai glm y al final el mejor modelo llm locla en caso que ninguno fucnionae"

## Specs
S1. ai-wrapper soporta proveedores API-backed (OpenAI-compatible upstream) definidos en `ai-wrapper/api_providers.toml`, además de GGUF y CLI.
S2. z.ai coding plan expuesto como grupo de modelos del wrapper (glm) con su API key, sin exponer la key en /v1/models.
S3. /v1/models incluye los modelos API con sus capacidades (context_length, supports_*).
S4. /v1/chat/completions enruta modelos API por passthrough HTTP (JSON y SSE streaming) al upstream.
S5. Extensión de compactación de pi/Gentle Shell con cadena de fallback ordenada por calidad y filtrada por context window del modelo actual de la sesión: ai-wrapper/claude-opus-5-5 → ai-wrapper/gemini-4-hydrogen → ai-wrapper/glm-5.4 → ai-wrapper/qwen3.5-9b (mejor local, 256k) → compactación default de pi.
S6. Si un candidato de la cadena no existe, no entra en el ctx o falla, se pasa al siguiente sin romper la compactación.
S7. Tests pytest cubren: registro de modelos API, passthrough no-stream y stream, y error de upstream.

## Tasks
T1 (S1,S3,S4,S7): DONE — main.py + 6 tests pytest (73 del suite en verde)
T2 (S2): DONE — nuc-infra/data/api_providers.toml (deploy, gitignored) + mount compose
T3: DONE — imagen local rebuild + contenedor recreado; /v1/models 25 modelos (6 glm); call real 200
T4 (S5,S6): DONE — extensión con cadena ctx-filtrada en ~/.pi y ~/.gentle-shell extensions
T5: DONE — sync service (gentle-shell+hermes, 6 glm) + pi models.json manual (glm-5.4/5.3-flash)
T6 (S7): DONE — no-stream 200 con reasoning_content, SSE stream en vivo con glm-5.4

## Log
L1: pedido original del usuario (arriba, verbatim).

L2: commit feat(ai-wrapper) + chore(infra) en branch feat/api-providers; contenedor vivo recreado con podman run (deploy real en ~/llama-cpp, sin .env compose).
