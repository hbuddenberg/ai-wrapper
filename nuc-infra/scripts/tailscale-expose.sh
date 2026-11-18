#!/usr/bin/env bash
# Publish the ai-wrapper endpoint (host port 5128) with HTTPS via Tailscale Funnel.
# Endpoint: https://<tailnet-hostname>/v1
#
# RULE (DO NOT CHANGE):
# - ai-wrapper runs on host port 5128 and MUST be exposed with HTTPS via Tailscale Funnel.
# - odysseus runs on host port 5120 (HTTP only, does not require HTTPS).
# -------------------------
set -euo pipefail

PORT="${1:-5128}"

command -v tailscale >/dev/null || {
  echo "tailscale CLI not found on this host."
  exit 1
}

# Expose via Funnel (public HTTPS with Let's Encrypt certificates):
tailscale funnel --bg "http://127.0.0.1:${PORT}" || tailscale serve --bg --https 443 "http://127.0.0.1:${PORT}"
tailscale funnel status

