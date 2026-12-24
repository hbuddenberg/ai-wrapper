#!/bin/bash
# auto-upgrade: refresh the appliance's ghcr images (weekly, via llama-auto-upgrade.timer).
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

IMAGES=(
    ghcr.io/hbuddenberg/llama-cpp/ai-wrapper:latest
    ghcr.io/hbuddenberg/llama-cuda:latest
    ghcr.io/hbuddenberg/llama-atomic:latest
    ghcr.io/hbuddenberg/llama-tom:latest
    ghcr.io/hbuddenberg/llama-bonsai:latest
    ghcr.io/hbuddenberg/llama-betelgeuse:latest
    ghcr.io/hbuddenberg/llama-moe:latest
)

wrapper_changed=0
for img in "${IMAGES[@]}"; do
    old=$(podman images -q "$img" 2>/dev/null | head -1)
    if ! podman pull -q "$img" >>"$LOG" 2>&1; then
        log "WARN: pull $img falló, se omite (se conserva la imagen actual)"
        continue
    fi
    new=$(podman images -q "$img" 2>/dev/null | head -1)
    if [ -n "$old" ] && [ "$old" = "$new" ]; then
        log "$img: sin cambios"
    else
        log "$img: actualizada"
        case "$img" in
            */ai-wrapper:latest) wrapper_changed=1 ;;
        esac
    fi
done

# --- Recreate ai-wrapper ONLY if its image changed AND no engine is loaded ---
if [ "$wrapper_changed" -eq 1 ]; then
    if podman ps --format '{{.Names}}' | grep -qx 'llama-engine'; then
        log "ai-wrapper: imagen nueva PERO hay un engine cargado — recreación diferida"
    elif (cd "$INFRA_DIR" && podman-compose up -d --force-recreate --no-deps ai-wrapper >>"$LOG" 2>&1); then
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

log "=== auto-upgrade end ==="
