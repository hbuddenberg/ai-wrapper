# llama-moe

Upstream `ggml-org/llama.cpp` pinned to `SOURCE_REF` (same commit as `llama-cuda`)
plus the llm-visuals expert-stats patch (MIT, https://github.com/DingoOz/llm-visuals):
`--expert-stats` flag and `GET /experts` (per-layer router top-k, hit histogram).
Used by gpu-viz's MoE expert view.

- `patches/llama-server-expert-stats.patch` is the upstream patch **ported to this pin**
  (its `server-context.cpp` includes/struct hunks drifted). The original is kept as
  `patches/*.upstream-9a3a0fbbe.patch`.
- Build: `podman build -t ghcr.io/hbuddenberg/llama-moe:latest .`
- Run with `--expert-stats --metrics`. The callback adds a device sync per MoE layer
  (a few % of decode speed); leave the flag off when you are not looking at the map.

## Upstream updates
Included in the daily `daily-engine-update` workflow matrix. If an upstream bump makes
`git apply --check` fail, the build job fails and the Dockerfile pin is NOT bumped;
re-port the rejected hunks (they are additive) into `patches/llama-server-expert-stats.patch`
and re-run the workflow.

Manual rebuild: `podman build -t ghcr.io/hbuddenberg/llama-moe:latest .`
