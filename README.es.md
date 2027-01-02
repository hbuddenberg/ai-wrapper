# llama-cpp — Electrodoméstico de IA para NUC

App de IA auto-alojada con aceleración GPU para un host uCore headless
(Fedora CoreOS + Podman CDI) con eGPU NVIDIA RTX 3060 12 GB. Expone un
único endpoint compatible con OpenAI con builds deterministas, gestión de
engine por ranura única (`llama-switch`), benchmark (`llama-bench`) y
auto-upgrade diario con timer systemd.

[Readme in English](README.md)

---

## Arquitectura (v2 — engine único via quadlet)

```
Cliente (opencode / curl / cualquier cliente compatible con OpenAI)
  │
  ▼  https://nuc-ai.emperor-betta.ts.net/v1   (funnel Tailscale 443)
llama-engine.service (quadlet, UN modelo en VRAM a la vez)
  │  imagen = ghcr.io/hbuddenberg/<engine>:latest
  │  exec   = regenerado por llama-switch desde models/<alias>/config.toml
  │
  ├─▶ llama-cuda    ← ggml-org/llama.cpp master (upstream stock)
  ├─▶ llama-tom     ← TheTom/llama-cpp-turboquant (fork TurboQuant)
  ├─▶ llama-atomic  ← AtomicBot-ai/atomic-llama-cpp-turboquant (fork MTP)
  ├─▶ llama-bonsai  ← PrismML-Eng/llama.cpp rama prism (ternary PQ2_0)
  ├─▶ llama-ingx    ← sudoingX/llama.cpp qwen4-rtx3060 (kernels para MoE en 12 GB)
  ├─▶ llama-rstrata ← RustingStrata (motor GGUF en Rust, expertos mmap, NVRTC)
  ├─▶ llama-strata  ← Niko1221/Strata (packs .strata, entrypoint por env)
  └─▶ llama-fermion ← runtime de Fermion Research (pesos .weights de Neutrino-2, `fermion serve`)
        │
        └── modelos en NVMe del host (~/models/<alias>/config.toml)

Funnel secundario: :6443 → 127.0.0.1:6080 (websockify)
```

**Auth:** cada pedido requiere `Authorization: Bearer <key>`. La clave
vive en `~/llama-cpp/api-key` (chmod 600) y `llama-switch` la inyecta en
el exec del engine. Los clientes (`opencode.json` en nuc-ai, nuc-cachios
y asus) la llevan en `provider.ai-wrapper.options.apiKey`.

---

## Herramientas

### `llama-switch` — gestor de modelo / engine

```bash
llama-switch --list                              # catálogo + activo
llama-switch gemma-4-12b-it-heretic --set cuda   # cambia y persiste el engine en config.toml
llama-switch --set ornith-1.0-9b-heretic-mtp atomic  # orden clásico equivalente
```

- Lee `~/models/<alias>/config.toml` (engine, ctx, ngl, KV, mmproj,
  extras) y regenera
  `~/.config/containers/systemd/llama-engine.container`; luego reinicia
  `llama-engine.service`.
- Se niega si el motor está ocupado (health check primero). Backup `.bak`
  antes de editar.
- `--set <engine>` persiste la elección en el config.toml del modelo.
- Los dialectos por engine viven en `llama_switch_render.py` (junto al
  script): flags de llama-server para `llama-*` (tom/atomic/bonsai/cuda/bel/
  ingx); `rustingstrata serve` (rstrata),
  `Exec=run` por variables de entorno (strata) y `fermion serve neutrino-2 ...`
  (fermion; los pesos se hallan con `FERMION_MODEL_DIR=/models/<alias>`,
  `UserNS=keep-id`; el runtime cerrado va bajo la Fermion Community License
  1.1, solo uso personal no comercial, atribución "Powered by Neutrino,
  Fermion Research"; config de referencia en
  `llama-fermion/neutrino-2.config.toml`). Solo `ctx_size` y `extra`
  pasan a los engines no-llama (`mmproj` se ignora con aviso; en strata
  `extra` se vuelve `STRATA_SET`, así que sus palabras deben ser
  `KEY=VALUE`; cualquier otra se rechaza con ERROR y no se escribe nada).
  El ai-wrapper no entrega su clave de cliente a strata/rstrata: genera una
  clave de engine aleatoria por arranque y la usa en sus propias llamadas.
- Opcional `[model] image = "..."` reemplaza `Image=` (default
  `ghcr.io/hbuddenberg/<engine>:latest`); `[model] env = { K = "v" }` agrega
  líneas `Environment=`. Las líneas propias del engine (volumen de caché en
  `~/.cache/llama-engine/<engine>`, `Ulimit`/`ShmSize` de strata) van en un
  bloque gestionado `# >>> llama-switch engine extras` dentro de
  `[Container]`, que se borra al volver a un engine llama-server.

### `llama-bench` — benchmark vía tailnet

```bash
llama-bench                                # los 7 modelos; restaura el activo al final
llama-bench ternary-bonsai-2-27b           # un solo modelo (queda activo)
```

- Llama a `https://nuc-ai.emperor-betta.ts.net/v1/chat/completions` por
  modelo (180 tokens, prompt fijo) y registra tokens/seg (timings nativo
  de llama.cpp), TTFT y validación de contenido (content **o**
  reasoning_content — incluye modelos thinking).
- Resultados: `~/llama-cpp/bench-results.csv` y `~/llama-cpp/bench-results.log`.

### `auto-upgrade.sh` — refresh diario de imágenes (timer systemd)

```bash
systemctl --user list-timers llama-auto-upgrade.timer   # próxima corrida (diario 03:00)
~/llama-cpp/auto-upgrade.log                             # historial
```

- CI publica cada imagen (`latest`); el script solo las baja. Los engines
  toman la imagen nueva en el próximo swap on-demand — nunca se toca un
  engine ocupado, y no hay builds locales ni ediciones de Dockerfile (los
  pins `SOURCE_REF` son del bot de CI).
- Recrea el contenedor ai-wrapper solo si cambió su propia imagen, diferido
  mientras haya un engine cargado.
- `Persistent=true` recupera corridas perdidas si la máquina estuvo apagada.
- Corre a diario a las 03:00 (hasta 15 min de retraso aleatorio); las
  imágenes sin cambios se omiten (solo se revisa el digest), así que una
  corrida diaria es barata.

---

## Mapping engine → modelo

| Modelo | Engine | Notas |
|--------|--------|-------|
| mn-violet-lotus-12b (activo) | llama-cuda | Q4_K_M, KV q8_0, ngl 99, 32k ctx, template `chatml` + `stop` por modelo |
| gemma-4-12b-it-heretic | llama-cuda | mmproj visión, thinking (--jinja) |
| ornith-1.0-9b-heretic-mtp | llama-atomic | MTP draft=3, ctx 131k |
| qwen3-vl-2b | llama-tom | visión F16 |
| qwen3.6-14b-a3b-fablevibes | llama-atomic | MoE MXFP4 |
| ternary-bonsai-2-27b | llama-bonsai | PQ2_0 — SOLO fork prism |
| ternary-bonsai-2-27b-heretic | llama-bonsai | PQ2_0 — SOLO fork prism |

**Reglas Bonsai (KNOWN_ISSUES PrismML):** los cuants ternary PQ2_0/PTQ1_0
solo son seguros en el fork prism (stock los corrompe en silencio); CUDA
12.4 requerido (13.3 crashea); `reasoning_effort: high` da HTTP 500 — usar
`xhigh` o `medium`.

---

## Build manual

```bash
cd ~/llama-cpp/llama-<engine>
podman build -t ghcr.io/hbuddenberg/llama-<engine>:latest .
systemctl --user restart llama-engine.service   # aplica en el próximo restart
```
