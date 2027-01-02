#!/bin/bash
# auto-upgrade: refresh the appliance's ghcr images (daily 03:00, via llama-auto-upgrade.timer).
#
# Current architecture (2026-12): SOURCE_REF bumps are done by the CI bot in the repo;
# engine images are built in CI and engines are launched ON DEMAND by ai-wrapper from
# ghcr tags. So upgrading is just: pull the images. The next engine swap picks the new
# image automatically — no local builds, no Dockerfile edits, no direct engine restarts,
# and a busy engine is never touched. Only the always-on ai-wrapper container is
# recreated when its own image changed, deferred while any engine is loaded.
set -u
LOG=~/llama-cpp/auto-upgrade.log
INFRA_DIR=~/llama-cpp/nuc-infra

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

log "=== auto-upgrade start ==="

WRAPPER_IMG=ghcr.io/hbuddenberg/llama-cpp/ai-wrapper:latest
IMAGES=(
    "$WRAPPER_IMG"
    ghcr.io/hbuddenberg/llama-cuda:latest
    ghcr.io/hbuddenberg/llama-atomic:latest
    ghcr.io/hbuddenberg/llama-tom:latest
    ghcr.io/hbuddenberg/llama-bonsai:latest
    ghcr.io/hbuddenberg/llama-betelgeuse:latest
    ghcr.io/hbuddenberg/llama-moe:latest
)

wrapper_pulled_new=0
for img in "${IMAGES[@]}"; do
    old=$(podman image inspect --format '{{.Id}}' "$img" 2>/dev/null || true)
    if ! podman pull -q "$img" >>"$LOG" 2>&1; then
        log "WARN: pull $img falló, se omite (se conserva la imagen actual)"
        continue
    fi
    new=$(podman image inspect --format '{{.Id}}' "$img" 2>/dev/null || true)
    if [ -n "$old" ] && [ "$old" = "$new" ]; then
        log "$img: sin cambios"
    else
        log "$img: actualizada"
    fi
    if [ "$img" = "$WRAPPER_IMG" ] && [ "$old" != "$new" ]; then
        wrapper_pulled_new=1
    fi
done

# --- Recreate ai-wrapper whenever its container lags the local latest image
#     (covers both fresh pulls and recreations deferred while an engine was loaded).
#     If the container is missing/uninspectable, fall back to "image changed in this run". ---
target_wrapper_id=$(podman image inspect --format '{{.Id}}' "$WRAPPER_IMG" 2>/dev/null || true)
running_wrapper_id=$(podman container inspect --format '{{.Image}}' ai-wrapper 2>/dev/null || true)
need_recreate=0
if [ -n "$target_wrapper_id" ]; then
    if [ -n "$running_wrapper_id" ]; then
        [ "$target_wrapper_id" != "$running_wrapper_id" ] && need_recreate=1
    else
        need_recreate=$wrapper_pulled_new
    fi
fi
if [ "$need_recreate" = 1 ]; then
    if podman ps --format '{{.Names}}' | grep -qx 'llama-engine'; then
        log "ai-wrapper: imagen nueva PERO hay un engine cargado — recreación diferida"
    else
        # compose bind-mounts this dir into ai-wrapper; it must exist on a fresh host.
        cache_dir="${ENGINE_CACHE_HOST_DIR:-/var/home/hbuddenberg/.cache/llama-engine}"
        mkdir -p "$cache_dir" 2>>"$LOG" || log "WARN: no se pudo crear el cache dir $cache_dir"
        if (cd "$INFRA_DIR" && podman-compose up -d --force-recreate --no-deps ai-wrapper >>"$LOG" 2>&1); then
            sleep 5
            if curl -sf --max-time 5 http://localhost:5128/health >/dev/null 2>&1; then
                log "ai-wrapper: recreado y saludable"
            else
                log "WARN: ai-wrapper recreado pero /health no respondió aún"
            fi
        else
            log "ERROR: recreación de ai-wrapper falló (ver $LOG)"
        fi
    fi
fi

log "=== auto-upgrade end ==="
