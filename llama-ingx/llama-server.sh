#!/usr/bin/env bash
# Entry shim: load the qwen4-rtx3060 kernel switches (env.sh) before the real
# llama-server. INGX_ENV=deep adds the long-context set (windows past 32K);
# INGX_ENV=off runs the branch like stock llama.cpp.
case "${INGX_ENV:-short}" in
  off) ;;
  deep) source /opt/ingx/env.sh deep ;;
  *) source /opt/ingx/env.sh ;;
esac
exec /opt/ingx/bin/llama-server "$@"
