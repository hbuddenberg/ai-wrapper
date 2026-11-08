#!/bin/bash
# llama-cpp auto-upgrade: refetch HEAD refs, rebuild engine images, restart engine if idle.
# Designed to run from llama-auto-upgrade.timer (weekly). Never touches a busy engine.
set -u
LOG=~/llama-cpp/auto-upgrade.log
BASE=~/llama-cpp
ENGINE_URL=http://127.0.0.1:5123

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

log "=== auto-upgrade start ==="

# --- 1. Resolve fresh HEAD refs per repo ---
head_sha() {  # owner/repo [branch]
    local repo=$1 branch=${2:-}
    local url="https://api.github.com/repos/$repo/commits"
    [ -n "$branch" ] && url="$url?sha=$branch&per_page=1" || url="$url?per_page=1"
    curl -s --max-time 15 "$url" | python3 -c "import sys,json;print(json.load(sys.stdin)[0]['sha'])" 2>/dev/null
}

declare -A REPO=(
    [llama-tom]="TheTom/llama-cpp-turboquant|"
    [llama-atomic]="AtomicBot-ai/atomic-llama-cpp-turboquant|"
    [llama-bonsai]="PrismML-Eng/llama.cpp|prism"
    [llama-cuda]="ggml-org/llama.cpp|master"
)

changed=()
for d in "${!REPO[@]}"; do
    IFS='|' read -r repo branch <<< "${REPO[$d]}"
    sha=$(head_sha "$repo" "$branch")
    [ -z "$sha" ] && { log "WARN $d: no se resolvió HEAD de $repo, se omite"; continue; }
    old=$(grep -oP 'ARG SOURCE_REF=\K[0-9a-f]{40}' "$BASE/$d/Dockerfile" 2>/dev/null)
    if [ "$old" != "$sha" ]; then
        sed -i "s/ARG SOURCE_REF=$old/ARG SOURCE_REF=$sha/" "$BASE/$d/Dockerfile"
        log "$d: ref $old -> $sha"
        changed+=("$d")
    else
        log "$d: sin cambios ($sha)"
    fi
done

# --- 2. Rebuild changed images (does NOT touch running containers) ---
built=()
for d in "${changed[@]}"; do
    log "build $d ..."
    if podman build -q -t "ghcr.io/hbuddenberg/$d:latest" -f "$BASE/$d/Dockerfile" "$BASE/$d" >> "$LOG" 2>&1; then
        log "build $d: OK"
        built+=("$d")
    else
        log "build $d: FALLO — se restaura Dockerfile previo"
        cp "$BASE/$d/Dockerfile.bak-auto-upgrade" "$BASE/$d/Dockerfile" 2>/dev/null
    fi
done

# --- 3. Restart engine ONLY if idle (new image only applies on restart) ---
if [ ${#built[@]} -gt 0 ]; then
    health=$(curl -s --max-time 5 "$ENGINE_URL/health" 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('status','unknown'))" 2>/dev/null)
    if [ "$health" = "ok" ]; then
        if systemctl --user restart llama-engine.service; then
            sleep 5
            systemctl --user is-active llama-engine.service >> "$LOG" 2>&1
            log "engine reiniciado con imagenes nuevas: ${built[*]}"
        else
            log "ERROR: restart del engine falló"
        fi
    else
        log "engine ocupado (health=$health) — restart diferido a la próxima corrida"
        log "NOTA: aplicar manual con: systemctl --user restart llama-engine.service"
    fi
fi

log "=== auto-upgrade end ==="
