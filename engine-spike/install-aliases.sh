#!/usr/bin/env bash
# Install (or --remove) the spike aliases under ~/models: one folder per engine with
# relative symlinks to the GSQ shard 1 (and, for engines that want both shards side by
# side, the UD-IQ4_XS n-gram table renamed as shard 2) plus its own config.toml.
# Existing model folders are never touched.
set -euo pipefail
MODELS=${MODELS:-$HOME/models}
SRC=qwen4-35b-a3b-gsq-iq3xxs
F1=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
F2=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
PLE=../qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
here=$(cd "$(dirname "$0")" && pwd)
for cfg in "$here"/aliases/*/config.toml; do
  alias=$(basename "$(dirname "$cfg")")
  dst="$MODELS/$alias"
  if [ "${1:-}" = --remove ]; then rm -rf -- "$dst"; echo "removed $dst"; continue; fi
  [ -e "$dst" ] && [ ! -f "$dst/.engine-spike" ] && { echo "skip $dst (not a spike folder)"; continue; }
  mkdir -p "$dst"; touch "$dst/.engine-spike"
  ln -sfn "../$SRC/$F1" "$dst/$F1"
  case "$alias" in *-strata) ln -sfn "$PLE" "$dst/$F2" ;; esac
  cp "$cfg" "$dst/config.toml"
  echo "installed $dst"
done
