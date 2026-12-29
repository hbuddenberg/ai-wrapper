#!/usr/bin/env bash
# Betelgeuse baseline spike.  Usage: engine-spike/run-betelgeuse.sh on|off
# on  = config.toml extra verbatim (DFlash2 draft), off = minus --spec-*/--model-draft/--cache-type-*-draft
set -eu
variant=${1:?on|off}
M=/models/qwen4-35b-a3b-gsq-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
base=(llama-server -m "$M" --host 0.0.0.0 --port 8080 -c 32768 -ngl 99 --flash-attn on
  --metrics --ple /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
  --batch-size 2048 --ubatch-size 512 --parallel 1 --cache-type-k nvfp4 --cache-type-v nvfp4
  --kv-host-mib 512 --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off
  --n-cpu-moe 25 --override-tensor 'blk.25.ffn_(up|down)_exps.weight=CPU,per_layer_token_embd.weight=CPU'
  --moe-cache-mib 2400 --moe-cache-cpu-share 0 --threads 4)
spec=(--spec-type draft-dflash2 --model-draft /models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
  --spec-draft-ngl 99 --cache-type-k-draft bf16 --cache-type-v-draft bf16 --spec-draft-n-ubatch 64
  --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive)
tail=(--cuda-graph-min-free-mib 96)
if [ "$variant" = on ]; then cmd=("${base[@]}" "${spec[@]}" "${tail[@]}"); else cmd=("${base[@]}" "${tail[@]}"); fi
podman rm -f spike-betelgeuse >/dev/null 2>&1 || true
podman run -d --name spike-betelgeuse --device nvidia.com/gpu=all -p 5130:8080 \
  -v /var/home/hbuddenberg/models:/models:ro,z ghcr.io/hbuddenberg/llama-betelgeuse:latest "${cmd[@]}"
printf '%q ' "${cmd[@]}" > /tmp/spike-cmd.txt
