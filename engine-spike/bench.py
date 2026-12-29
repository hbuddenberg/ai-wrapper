#!/usr/bin/env python3
"""Engine spike bench (stdlib only).  Run with:  python3 -I engine-spike/bench.py ...

One method for every engine (so numbers are comparable across llama-server
forks, RustingStrata, Strata, Seppia):

* Every request is STREAMED (`stream: true`, `stream_options.include_usage`).
* TTFT         = wall time from sending the request to the first SSE chunk that
                 carries generated text (`delta.content` / `reasoning_content`).
* decode tok/s = (completion_tokens - 1) / (t_last_token - t_first_token),
                 client-side, excluding TTFT/prefill.  completion_tokens comes
                 from the final `usage` chunk; if the server sends none, the
                 number of text-bearing chunks is used (`tokens_source`).
* prefill tok/s = prompt_tokens / TTFT on a ~8k-token prompt with max_tokens 1
                 (prompt starts with a random nonce so no prefix cache can hit).
* Server-reported `timings` (llama-server style), when present, are stored
  verbatim in `server_timings` for reference only; never the headline.

Decode test: 1 warmup + N (default 3) runs of a fixed request
("Write a Python function is_prime(n) with tests", max_tokens 512,
temperature 0).  The prompt is identical across runs (a prefix cache may
shorten TTFT of later runs; decode tok/s is unaffected).

Resources, sampled in a background thread during the health wait and bench:
peak GPU memory used (nvidia-smi, whole GPU, MiB, plus delta vs. the baseline
taken at bench start), peak container memory (`podman stats --no-stream`,
with --container).  Load time = container StartedAt (`podman inspect`) ->
first HTTP 200 of /health (falls back to /v1/models when /health is 404),
only with --wait-health.

Memory guard: if MemAvailable (/proc/meminfo) drops below --min-avail-mib the
bench aborts; with --container it also runs `podman stop` on that container.

Output: one JSON line appended to --out (default engine-spike/results.jsonl)
and a human summary on stdout.  Exit 0 = bench complete, 1 = errors recorded.

Example:
  podman run -d --name spike-rstrata ... localhost/llama-rstrata:spike serve ...
  python3 -I engine-spike/bench.py --engine rustingstrata --variant mtp1 \\
      --base-url http://127.0.0.1:5130 --model qwen4-35b-a3b-gsq-iq3xxs \\
      --container spike-rstrata --wait-health 1200 --command "<exact cmd>"
"""

import argparse
import datetime
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

DECODE_PROMPT = "Write a Python function is_prime(n) with tests"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")


def mem_available_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def gpu_used_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        vals = [int(x) for x in out.split() if x.strip().isdigit()]
        return sum(vals) if vals else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


_UNITS = {"b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
          "kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40}


def to_mib(text):
    t = text.strip().lower().replace(" ", "")
    num = ""
    for ch in t:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            break
    unit = t[len(num):] or "b"
    if not num or unit not in _UNITS:
        return None
    return float(num) * _UNITS[unit] / 2**20


def container_mem_mib(name):
    try:
        out = subprocess.run(
            ["podman", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return to_mib(out.split("/")[0]) if out else None  # "5.1GB / 16.6GB"
    except (OSError, subprocess.SubprocessError):
        return None


def container_started_at(name):
    try:
        out = subprocess.run(
            ["podman", "inspect", "--format", "{{.State.StartedAt.UnixNano}}", name],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return int(out) / 1e9 if out.isdigit() else None
    except (OSError, subprocess.SubprocessError):
        return None


class Monitor(threading.Thread):
    def __init__(self, container, min_avail_mib, interval=1.0):
        super().__init__(daemon=True)
        self.container = container
        self.min_avail = min_avail_mib
        self.interval = interval
        self.stop_evt = threading.Event()
        self.peak_vram = None
        self.peak_rss = None
        self.min_avail_seen = None
        self.low_memory = False
        self._n = 0

    def run(self):
        while not self.stop_evt.is_set():
            v = gpu_used_mib()
            if v is not None:
                self.peak_vram = v if self.peak_vram is None else max(self.peak_vram, v)
            if self.container and self._n % 3 == 0:  # podman stats is slow
                r = container_mem_mib(self.container)
                if r is not None:
                    self.peak_rss = r if self.peak_rss is None else max(self.peak_rss, r)
            a = mem_available_mib()
            if a is not None:
                self.min_avail_seen = a if self.min_avail_seen is None else min(self.min_avail_seen, a)
                if a < self.min_avail:
                    self.low_memory = True
            self._n += 1
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=60)


class LowMemory(RuntimeError):
    pass


def http_status(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError, ValueError):
        return None


def wait_health(base, deadline_s, monitor):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if monitor.low_memory:
            raise LowMemory("MemAvailable below threshold during load")
        s = http_status(base + "/health")
        if s == 200:
            return time.time(), "/health"
        if s == 404 and http_status(base + "/v1/models") == 200:
            return time.time(), "/v1/models"
        time.sleep(2)
    return None, None


def stream_chat(base, model, messages, max_tokens, timeout, api_key=None):
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    t_send = time.time()
    t_first = t_last = None
    chunks = 0
    usage = timings = finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.time()
    if t_first is None:
        raise RuntimeError("no generated text in stream")
    if usage and usage.get("completion_tokens"):
        ctoks, src = int(usage["completion_tokens"]), "usage"
    else:
        ctoks, src = chunks, "chunks"
    span = (t_last - t_first) if t_last > t_first else None
    return {
        "ttft_s": round(t_first - t_send, 3),
        "wall_s": round(t_end - t_send, 3),
        "completion_tokens": ctoks,
        "tokens_source": src,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "decode_tps": round((ctoks - 1) / span, 2) if span and ctoks > 1 else None,
        "finish_reason": finish,
        "server_timings": timings,
    }


def long_prompt(target_tokens):
    # ~11 tokens per line on Qwen-family tokenizers; the real count is the
    # server's usage.prompt_tokens.
    rnd = random.Random(1234)
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
             "lima mike november oscar papa quebec romeo sierra tango uniform").split()
    lines = ["Line %04d: %s." % (i, " ".join(rnd.choice(words) for _ in range(7)))
             for i in range(target_tokens // 11)]
    nonce = "%016x" % random.SystemRandom().getrandbits(64)
    return ("Session %s. Read the log below, then answer with one word: how many lines?\n\n"
            % nonce) + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Engine spike bench (see module docstring)")
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:5130")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True, help="label, e.g. rustingstrata")
    ap.add_argument("--variant", default="", help="label, e.g. mtp1 / mtp0")
    ap.add_argument("--command", default="", help="exact engine command, stored verbatim")
    ap.add_argument("--container", default="", help="podman container (memory, load time, abort)")
    ap.add_argument("--wait-health", type=float, default=0,
                    help="seconds to wait for /health 200 and measure load time (0 = skip)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prefill-tokens", type=int, default=8192)
    ap.add_argument("--timeout", type=float, default=1800, help="per request, seconds")
    ap.add_argument("--min-avail-mib", type=int, default=1500)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    api_key = os.environ.get("BENCH_API_KEY")

    rec = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "engine": args.engine, "variant": args.variant, "model": args.model,
        "base_url": base, "command": args.command,
        "method": "stream; ttft=first text chunk; decode=(ctoks-1)/(t_last-t_first); "
                  "prefill=prompt_tokens/ttft",
        "baseline_vram_mib": gpu_used_mib(), "load_s": None, "health_path": None,
        "runs": [], "prefill": None, "errors": [],
    }
    mon = Monitor(args.container or None, args.min_avail_mib)
    mon.start()
    try:
        if args.wait_health:
            t_ok, path = wait_health(base, args.wait_health, mon)
            if t_ok is None:
                raise RuntimeError("health not 200 within %ss" % args.wait_health)
            rec["health_path"] = path
            started = container_started_at(args.container) if args.container else None
            rec["load_s"] = round(t_ok - started, 1) if started else None
        msgs = [{"role": "user", "content": DECODE_PROMPT}]
        print("warmup ...", flush=True)
        stream_chat(base, args.model, msgs, args.max_tokens, args.timeout, api_key)
        for i in range(args.runs):
            if mon.low_memory:
                raise LowMemory("MemAvailable below threshold")
            r = stream_chat(base, args.model, msgs, args.max_tokens, args.timeout, api_key)
            rec["runs"].append(r)
            print("run %d: %s tok/s, ttft %ss, %s tokens"
                  % (i + 1, r["decode_tps"], r["ttft_s"], r["completion_tokens"]), flush=True)
        if mon.low_memory:
            raise LowMemory("MemAvailable below threshold")
        print("prefill ~%d tokens ..." % args.prefill_tokens, flush=True)
        p = stream_chat(base, args.model,
                        [{"role": "user", "content": long_prompt(args.prefill_tokens)}],
                        1, args.timeout, api_key)
        pt = p.get("prompt_tokens")
        p["prefill_tps"] = round(pt / p["ttft_s"], 1) if pt and p["ttft_s"] else None
        rec["prefill"] = p
    except LowMemory as e:
        rec["errors"].append("low_memory: %s (min seen %s MiB)" % (e, mon.min_avail_seen))
        if args.container:
            subprocess.run(["podman", "stop", "-t", "5", args.container],
                           capture_output=True, timeout=120)
            rec["errors"].append("stopped container " + args.container)
    except Exception as e:  # record and still write the line
        rec["errors"].append("%s: %s" % (type(e).__name__, e))
    finally:
        mon.stop()

    tps = [r["decode_tps"] for r in rec["runs"] if r.get("decode_tps")]
    rec["decode_tps_median"] = round(statistics.median(tps), 2) if tps else None
    rec["peak_vram_mib"] = mon.peak_vram
    rec["peak_vram_delta_mib"] = (mon.peak_vram - rec["baseline_vram_mib"]
                                  if mon.peak_vram is not None and rec["baseline_vram_mib"] is not None
                                  else None)
    rec["peak_container_mem_mib"] = round(mon.peak_rss) if mon.peak_rss is not None else None
    rec["min_mem_available_mib"] = mon.min_avail_seen

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")

    pre = rec["prefill"] or {}
    print("\n== %s %s (%s) ==" % (args.engine, args.variant, args.model))
    print("load            : %s s (%s)" % (rec["load_s"], rec["health_path"]))
    print("decode tok/s    : %s  median %s" % (tps, rec["decode_tps_median"]))
    print("ttft s          : %s" % [r["ttft_s"] for r in rec["runs"]])
    print("prompt tokens   : %s" % [r["prompt_tokens"] for r in rec["runs"]])
    print("prefill         : %s tokens, ttft %s s, %s tok/s"
          % (pre.get("prompt_tokens"), pre.get("ttft_s"), pre.get("prefill_tps")))
    print("peak VRAM MiB   : %s (delta %s)" % (rec["peak_vram_mib"], rec["peak_vram_delta_mib"]))
    print("peak ctr mem MiB: %s   min MemAvailable MiB: %s"
          % (rec["peak_container_mem_mib"], rec["min_mem_available_mib"]))
    if rec["errors"]:
        print("errors          : %s" % rec["errors"])
    print("appended to %s" % args.out)
    return 1 if rec["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
