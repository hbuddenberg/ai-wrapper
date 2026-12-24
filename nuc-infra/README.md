# nuc-infra

Orchestration repository for the NUC AI appliance (uCore / Fedora CoreOS +
Podman CDI, RTX 3060 12GB eGPU). Contains no source code — only deployment
configuration. Clone it directly onto the host.

## Architecture

- `ai-wrapper` is the **single OpenAI-compatible endpoint** of the appliance
  (host port **5128**, published via Tailscale Funnel HTTPS). LibreChat, Hermes on
  nuc-ai and any other OpenAI client all talk to it.
- **Port Rule**: `ai-wrapper` runs on host port `5128` (HTTPS required via Funnel).
  `odysseus` runs on host port `5120` (HTTP only, no HTTPS needed).
- The inference engines (`llama-atomic`, `llama-tom`) are **not** compose
  services: ai-wrapper launches them on demand through the host Podman socket
  and guarantees only one ever holds the GPU (strict VRAM isolation with a
  1.5s cooldown between swaps).
- Models are auto-discovered: each folder under `data/models/` holds a GGUF
  plus a `config.toml` declaring its alias, engine and llama-server args.
  Adding a model = adding a folder. No code or compose changes.

## Setup

```bash
cp env.example .env            # then fill in the secrets
./scripts/fetch-models.sh      # download GGUF weights to data/models/
podman pull ghcr.io/$GH_USER/llama-atomic:latest
podman pull ghcr.io/$GH_USER/llama-tom:latest
podman-compose up -d
./scripts/tailscale-expose.sh  # publish HTTPS endpoint via Tailscale Funnel
```

The rootless Podman socket must be enabled on the host:

```bash
systemctl --user enable --now podman.socket
```

To make the tailscale serve/funnel mapping persistent across reboots on uCore,
`tailscale funnel --bg` persists in tailscaled state.

## Endpoints

| Service         | URL                                                |
| --------------- | -------------------------------------------------- |
| LibreChat       | `http://<host>:3000`                               |
| Odysseus        | `http://<host>:5120` (HTTP only)                   |
| AI API (local)  | `http://localhost:5128/v1` (Bearer auth)           |
| AI API (HTTPS)  | `https://<tailnet-hostname>/v1` (Tailscale Funnel) |

## Memory budget (idle)

MongoDB is capped via `--wiredTigerCacheSizeGB 0.25`; engines do not run at
idle. Total infra target: < 1.2GB RAM.

## Note: LibreChat model-list hook (removed 2026-12)

The `nuc-model-hook` timer and its scripts (`model-hook.sh`,
`auto_discover_models.*`, `model-watcher.sh`, `add-model.sh`) used to
regenerate `nuc-infra/config/librechat.yaml` from the models directory and
restart LibreChat. They were removed: LibreChat is not deployed on the
appliance anymore, the scripts hardcoded host paths, and their generated
config renamed `WRAPPER_API_KEY` to `WRAPI_KEY`, which breaks every
documented consumer. The authoritative model list is ai-wrapper's
`GET /v1/models`; `ai-wrapper/scripts/sync_models.py` (timer
`ai-wrapper-model-sync.timer`) propagates it to Gentle Shell and Hermes.
If LibreChat ever comes back, regenerate `librechat.yaml` from that
endpoint instead of restoring the old scripts (archived under
`~/llama-cpp-local-backup-20261224/host-leftovers/`).
