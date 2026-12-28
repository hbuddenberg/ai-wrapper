# Qwen tournament: best official Qwen per generation on this host

Compare official Qwen 3.5 / 3.6 / 3.8 / 4 (best GGUF that fits RTX 3060 12 GiB + 16 GiB RAM),
each tuned for this hardware on top of the official sampling; add MoE, MTP and token-prediction
(speculative) variants. Quality: gpu-viz full battery. Speed: fixed-prompt decode/prefill t/s.

## Specs
- S1: "busca las mejores versuones de los 3.8 3.6 etc para comoarsr... pero que la confgiuracuon sea lo mejro para etse hardware en relacionn al offciial"
- S2: "veamos cual es lammejro version en este hardware y agrega vercioens moe mtp y prediccion de token"
- S3: "descargate el 3.6 original y revsia la verdionque fucnionen aca ... paraa asi hacer comparativa real..."
- S4: "y la idea es que los optimices para qye fucnionen de la mejro forma posiibel"

- S5: "posibilidades de tener contextos mas grandes para estos modelso (si se puede haz un bkp de la cofngi actual y genera las nuevas)"

## Tasks
- [x] T1 (S1,S3): download official GGUFs: unsloth 3.5/3.6 27B UD-IQ3_XXS + 35B-A3B UD-IQ4_XS, 3.8-27B UD-IQ3_XXS, Arki05 3.8 3.15bpw — route inline
- [x] T2 (S2,S4): speed sweep per model: GPU split (--fit / -ngl / --n-cpu-moe), KV type, ubatch — inline
- [x] T3 (S2): token-prediction variants: MTP (draft-mtp, embedded head), DFlash2 where VRAM allows, ngram-mod — inline
- [x] T4 (S1): gpu-viz full battery over the final set; quality + speed table — inline
- [x] T5: write configs back (models dir) and record results here

- [x] T6 (S5): backup configs (config.toml.bak-ctx16k-20261225), sweep ctx per model (KV type, n-cpu-moe, kv-host-mib) with load + VRAM + needle at ~85 % ctx, write the largest working ctx per model — inline

## Log
- L1: "bsica una version de qwen 3.8 que quepa en este hardware... queior hacer competir qwen3.5 3.6 3.8 y 4 mas que todo para ver calidad"
- L2: Official sampling (model cards): 3.5 thinking presence 1.5; 3.6/3.8/4 thinking presence 0.0; all temp 1.0 top_p 0.95 top_k 20 min_p 0.
- L3: gpu-viz bench sends temperature 0.7 in every request (bench.run_once) - same for all models, not official.
- L4: Speculative decoding (MTP/DFlash2/ngram) preserves the output distribution: it changes speed only, so quality is measured once per model and spec variants are measured for speed.
- L5: llama-cuda 5090ef2 supports --spec-type draft-mtp, draft-dflash2, ngram-mod and --fit.
- L6: Speed sweep (decode t/s, mean of code/prose/json, 640 tok, temp 1.0; /tmp/qwen-tune/results.jsonl):
  dense 27B - 3.8 unsloth UD-IQ3_XXS: MTP n2 33.6 (accept 53-83 %), MTP n3 31.7, base 21.6, KV q4 21.5, ngram 21.4;
  3.8 Arki05 3.15bpw: base 20.8, ngram 20.6 (no MTP head); 3.6 UD-IQ2_M MTP: MTP n2 33.2, base 20.9;
  3.5 UD-IQ3_XXS: 19.7 (11.9 GiB VRAM, no MTP head); 3.6 UD-IQ3_XXS (11.2 GiB, partial CPU): 3.1-4.8 -> dropped.
  MoE 35B-A3B UD-IQ4_XS - 3.6: n-cpu-moe 18 = 14.2-15.2, MTP n2 14.7 / n3 14.4 (no gain: CPU-bound experts), ncmoe20 11.1, fit 10.0, ncmoe16 9.5, ncmoe14 OOM;
  3.5: ncmoe18 14.4, fit 10.3; Qwen4 (Betelgeuse, DFlash2, current config) 10.9. ngram-mod never helps on these prompts.
- L7: Root causes of failed loads: `--fit on` aborts when n_gpu_layers is set ("n_gpu_layers already set by user", then OOM); non -MTP GGUFs have no MTP layers ("model doesn't contain MTP layers"). ai-wrapper waited load_timeout on each -> fixed (ef04d73, ba47e90).
- L8: Final configs written in ~/models: qwen3.8-27b + draft-mtp n2; qwen3.6-27b-mtp-iq2m + draft-mtp n2 (fit off, ngl 99); qwen3.5/3.6-35b-a3b(-mtp) fit off + n-cpu-moe 18 + ngl 99; MTP off on MoE.
- L9: User chose official per-model sampling for the quality battery; runner /tmp/qwen-tune/battery.py (gpu-viz cases, temperature stripped). gpu-viz to gain a sampling mode + hard cases (gpu-viz T21/T22).
- L10: Quality (official per-model sampling; 29 cases every model ran = 21 base + 8 hard; /tmp/qwen-tune/final.jsonl, gpu-viz records 53-60):
  qwen4-35b-a3b 28/29 (96.6 %, 92.9 s and 941 tok per correct); qwen3.8-27b 27/29 (93.1 %, 47.3 s, 1388 tok);
  qwen3.8-27b-arki05 27/29 (68.8 s); qwen3.5-35b-a3b 26/29 (141.7 s); qwen3.6-27b-mtp-iq2m 25/29 (57.9 s);
  qwen3.5-27b 25/29 (105.1 s); qwen3.6-35b-a3b-mtp 25/29 (159.9 s; 21/21 base but 4/8 hard); qwen3.5-9b 23/29 (53.5 s).
  hard.instruct_multi failed for every model.
- L11: qwen3.5-27b needs fit off + ngl 99 + batch 1024 / ubatch 256: --fit offloaded layers under RAM pressure (3.4 t/s), fit off with ubatch 512 crashed on long prompts (11.9 GiB VRAM).
- L12: ai-wrapper load-crash fix deployed (auto-upgrade recreate 22:09); live check: a GGUF without MTP layers + draft-mtp -> 503 "exited during load (exit code 1: ... failed to create MTP context ...)" in 16 s (was 240-600 s).
- L13: Fixed (4dac52f, deployed 22:28): engine dying after load -> 503 "died during the request (...)" and the next request reloads it; idle >30 s engines are checked before reuse. Live: podman kill -> 503 in 4 s, next request reloaded (10 s); kill + 35 s idle -> transparent reload (10 s).
- L14: S5 context sweep (/tmp/qwen-tune/ctx.jsonl; needle = 6-digit code at 40 % depth, all found). Backups: ~/models/<m>/config.toml.bak-ctx16k-20261225. Applied:
  qwen3.6-35b-a3b(-mtp), qwen3.5-35b-a3b 16k -> 128k (KV q8, n-cpu-moe 22; ~11.6 t/s, prefill ~220 t/s, needle 94k OK);
  new aliases qwen3.6-35b-a3b-256k / qwen3.5-35b-a3b-256k (KV q4, ncmoe 22; 8.7 / 9.5 t/s; needle 103k OK; weights hardlinked);
  qwen4-35b-a3b 16k -> 64k (kv-host-mib 512; needle 47k OK in 560 s, prefill 95 t/s; 128k loads but a ~94k prompt outlives the 600 s proxy read timeout -> HTTP 500);
  qwen3.8-27b-arki05 -> 56k KV q4 (needle 36k OK, prefill 546 t/s); qwen3.8-27b and qwen3.6-27b-mtp-iq2m -> 32k KV q4 + ubatch 256 / batch 1024 (MTP draft needs its own KV: 48k OOM);
  qwen3.5-27b -> 24k KV q4 (32k OOM). All 10 changed aliases verified to load and answer (job-27).
- L15: Follow-up: ai-wrapper maps an upstream httpx.ReadTimeout (very long prefill) to an unhandled 500; should be 504 with a clear message.
- L16: User: "sinu. mensjae demora mas hay forma de entregar una parte y continuar desde ahi... ??" -> ai-wrapper 1572552: ENGINE_READ_TIMEOUT_S (default 3600 s), SSE ': keep-alive' every 15 s while the engine is silent (timer runs while llama-server withholds headers until the first token — verifier finding), never inside an event, bounded queue; non-stream timeout -> 504 advising stream=true. 232 tests. Live (deployed 01:29): Qwen4, ~52k-token prompt streamed: 17 keep-alives, first token at 325 s, needle 482913 found, total 354 s. Continuation: llama-server cache_prompt reuses an already processed prefix on the next turn; reuse after a mid-prefill disconnect is not verified.
- L17: User: "quiero agregar en casos de memora vram y ram llena ver la posibilidsd de dejar algo disponible para otros procesos del sistema y un sistema de limpieza al esta copada de si no esta en uso dursnte 1 hora limpiar vram y ram de estos". ai-wrapper d2f8ee0+174c491+d1c17a4:
  ENGINE_RAM_RESERVE_MB (1024) -> engine container podman --memory (host MemTotal - reserve) = 14815 MiB; ENGINE_VRAM_RESERVE_MB (128) -> after a 1-token warm-up (CUDA graphs/MTP draft allocate on first decode) free VRAM is measured via nvidia-smi (CDI); less than reserve -> engine stopped + 503 naming free/reserve;
  ENGINE_IDLE_UNLOAD_S (3600) -> maintenance loop stops an engine idle that long (VRAM+RAM freed), persistent preloads also age. Each guard disabled with 0. Verifier PASS; 262 tests.
  Live: qwen3.8-27b free 218 MiB, qwen3.8-27b-arki05 300, qwen3.5-27b 138; Memory cap 15533604864 B. Configs trimmed to honour the reserve: qwen3.8-27b 32k -> 24k, qwen3.8-27b-arki05 56k -> 48k.
- L18: User: "OK quiero hacer un apartado para agregar vision..." then "No quieor usar herramientas de terceros..." -> native vision instead of a bridge/tool: Qwen3.5/3.6/3.8 are Qwen3_5ForConditionalGeneration (multimodal); downloaded official unsloth mmproj-F16 (0.86 GiB) and ran it on CPU (--no-mmproj-offload, 0 VRAM, ~0.9 GiB RAM while loaded): qwen3.8-27b, qwen3.6-27b, qwen3.6-35b-a3b (+mtp, +256k, shared mmproj hardlink). Backups config.toml.bak-prevision-20261228. gpu-viz vision cases (official sampling): all five 3/4 — ocr failed (espera "GPU-VIZ 4821"), ocr_sentence/count/color passed. Live image latency 1-6 s once loaded. Small VLM sidecar candidates (Qwen3.5-2B/4B, LFM2.5-VL) discarded; downloads removed.
- L19: User: "pero la idea es usar sidecar para vision en modelos que no tienen..." -> ai-wrapper 164b286 (deployed 18:36): vision bridge for local models without mmproj. Sidecar = model folder vision-sidecar (Qwen3.5-2B Q4_K_M + mmproj-F16.gguf, ngl 0, ctx 4096, thinking off) run CPU-only on the engine network (stub libcuda in ~/models/.vision-stubs so the CUDA image boots without the GPU device; no VRAM). Image parts (data: URLs only) are described by the sidecar (question passed as context, cache sha256 LRU 64) and replaced by a text part; scan/CLI/API models untouched; models with mmproj untouched. Sidecar: started on first need under lock, --memory cap = host RAM - ENGINE_RAM_RESERVE_MB, stopped by maintenance after ENGINE_IDLE_UNLOAD_S, removed at wrapper startup/shutdown; 503 clear messages. CPU benchmark: Qwen3.5-2B 3/4 gpu-viz vision cases 7-12 s/image; 4B equal 12-21 s. Verifier PASS-WITH-GAPS -> stale-container rm before run, lifespan cleanup, last_used global fixed; 15 tests, suite 277. Live: lfm2.5-8b-agent + image -> "La figura es azul." in 42.9 s (sidecar start+describe+engine load); sidecar Up, VRAM unchanged by the sidecar.
