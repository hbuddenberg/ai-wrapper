#!/usr/bin/env bash
# GPU guard before each spike start: llama-engine.service must be inactive and
# no non-spike process may hold GPU memory.  Exit 0 = GPU free, 2 = busy.
# Usage: engine-spike/guard.sh  (prints state; never stops anything itself)
set -u
svc=$(systemctl --user is-active llama-engine.service 2>/dev/null || true)
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true)
spike=$(podman ps --filter name=spike- --format '{{.Names}}' 2>/dev/null || true)
echo "llama-engine.service=$svc"
echo "gpu-apps=[${apps}]"
echo "spike-containers=[${spike}]"
echo "mem-available-mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
if [ "$svc" = "active" ] || [ "$svc" = "activating" ] || [ -n "$apps" ] || [ -n "$spike" ]; then
  echo "GPU BUSY"; exit 2
fi
echo "GPU FREE"
