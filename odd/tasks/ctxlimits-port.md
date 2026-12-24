# ctxlimits-port

Port the unpublished "real context windows" feature from the host-only repo
`~/llama-cpp/ai-wrapper-ctx` (commits 59c9384 + ea5a1e3, 2026-12-15) onto the current
`ai-wrapper/` in main. Source snapshot: `.port-src/ai-wrapper-ctx/` (local, git-excluded).

## Specs

- S1. User decision (verbatim): "Portarla a main (recomendado)" — "La integro sobre el main.py actual con tests, como feature trackeada en commits revisables, build y deploy a latest."
- S2. Source commit message (verbatim): "feat: advertise real context windows and adapt to them per backend (CLI derived budget, API upstream discovery, preflight)". Source module docstring (verbatim): "advertise each model's REAL context window, and adapt to it, instead of one hard-coded default."
- S3. Add `ai-wrapper/ctxlimits.py` with `parse_upstream_limits`, `prompt_budget_bytes`, `estimate_prompt_tokens`, `requested_output_tokens`, `check_fits` (behavior as in `.port-src/ai-wrapper-ctx/at-ea5a1e3/ctxlimits.py`).
- S4. CLI models (`cli_providers.toml`) advertise their real window: `context_length` / `max_output_tokens` per model and per provider default, as in the source `cli_providers.toml`; `max_prompt_bytes` stays a TRANSPORT cap only (agy). Inline CLI prompt budget is derived from the window via `prompt_budget_bytes`, capped by `max_prompt_bytes`; overflow is spilled to files by the existing `_build_cli_prompt`/`write_context_files` path in main, never dropped.
- S5. API models: window comes from config, then upstream `/v1/models` discovery (sending the provider key only to that provider's own models endpoint), then default; a failed refresh keeps previously learned windows.
- S6. Preflight: API route and local route reject a request that clearly cannot fit with a clear HTTP 400 `context_length_exceeded` (local: larger than `ctx_size`).
- S7. Dockerfile ships `ctxlimits.py` in the image. Existing behavior of models/requests that fit is unchanged; full ai-wrapper suite stays green; README documents the new `context_length` / `max_output_tokens` keys.
- S8. After merge: CI image build succeeds, image deployed on Nuc-AI, `/v1/models` shows real windows, a normal request to a local, a CLI and an API model still succeeds, and an oversized request to a local model returns 400 `context_length_exceeded`. Then `~/llama-cpp/ai-wrapper-ctx` is moved to the host backup so the deploy clone is clean.

## Tasks

- T1 | S3-S7 | worker (gentle-ai-worker) then parent inline after quota failure | commit: 2ad24d7
- T2 | S5 S6 | parent inline (verify agent unavailable: quota). Evidence: key sent only to own base_url (test_refresh_sends_the_provider_key_to_its_own_models_endpoint + code review of refresh_api_limits), local preflight uses client-requested output only (test_local_preflight_ignores_the_server_injected_default_output_budget), 400 with no engine swap (test_local_route_rejects...), failed refresh keeps windows (test_failed_refresh_keeps...), tools payload counted (estimate_prompt_tokens), suite 193/193, no pre-existing test modified (git show --stat) | commit: n/a
- T3 | S8 | parent inline: pushed, CI 51621783426 success, deployed (image 27ae222b), live checks all pass (see L4), ai-wrapper-ctx moved to backup; ~/llama-cpp clean at 693d288 | commit: n/a

## Log

- L1 (user, verbatim): "OK continua con eso... no quiero ningun pendiente y lo quiero todo probado"
- L2 (user decision, verbatim option): "Portarla a main (recomendado)"
- L3 evidence: uncommitted work in ai-wrapper-ctx (+200 main.py, +12 tests) is already in main (1 line missing); the committed feature is not (62/70 main.py lines, all cli_providers lines missing).
- L4 (2026-12-24, S8 live checks on Nuc-AI): /v1/models real windows (violet 32768 from ctx_size; claude-haiku 1048576/128000 with prompt_budget_bytes 2347468; glm5.3-flash 1048576/65536 source=config). pong 200: mn-violet-lotus-12b (local), gemini-4-hydrogen (agy CLI), glm5.3-flash (API). claude-haiku 502 from upstream 5-hour quota limit (external, not a regression). Oversized local request (ctx 32768): HTTP 400 code=context_length_exceeded with clear message. Deploy clone ~/llama-cpp clean (0 items) at 693d288.
