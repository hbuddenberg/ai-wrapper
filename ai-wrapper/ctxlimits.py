"""Context-window awareness shared by every backend kind (local GGUF, ACP CLI, remote API).

Principle: advertise each model's REAL context window, and adapt to it, instead of one
hard-coded default. Three pieces:

* ``parse_upstream_limits``  learn windows/outputs from an OpenAI-compatible ``/v1/models``.
* ``prompt_budget_bytes``    inline-prompt budget for CLI backends: derived from the window,
                             capped by an optional transport limit (e.g. agy cuts big prompts).
                             Overflow is spilled to files by ``_build_cli_prompt``, never dropped.
* ``check_fits``             best-effort preflight for API/local backends so an oversized request
                             gets a clear ``context_length_exceeded`` instead of an opaque upstream error.
"""
from __future__ import annotations

import json

# Deliberately different on purpose: tokens are *under*-estimated for the preflight (so we
# only reject requests that clearly do not fit) and *over*-estimated for the byte budget
# (so a prompt that is allowed inline really fits).
PREFLIGHT_BYTES_PER_TOKEN = 4
BUDGET_BYTES_PER_TOKEN = 3
BUDGET_SAFETY = 0.85
IMAGE_TOKENS = 1500  # flat charge per image part; base64 payload size says nothing about tokens
MIN_BUDGET_BYTES = 16_000


def _positive_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def parse_upstream_limits(payload) -> dict[str, dict[str, int]]:
    """``{model_id: {"context_length": n, "max_output_tokens": n}}`` from a ``/v1/models`` body.

    Understands the field names used by OpenAI-compatible gateways: ``context_window`` /
    ``max_input_tokens`` / ``context_length`` and ``max_output_tokens`` / ``max_completion_tokens``.
    Entries without a usable window are skipped, never guessed.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    out: dict[str, dict[str, int]] = {}
    for m in data if isinstance(data, list) else []:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str):
            continue
        ctx = next((n for k in ("context_window", "max_input_tokens", "context_length")
                    if (n := _positive_int(m.get(k)))), None)
        if ctx is None:
            continue
        limits = {"context_length": ctx}
        out_tok = next((n for k in ("max_output_tokens", "max_completion_tokens")
                        if (n := _positive_int(m.get(k)))), None)
        if out_tok is not None:
            limits["max_output_tokens"] = out_tok
        out[m["id"]] = limits
    return out


def prompt_budget_bytes(context_length: int, max_output_tokens: int, transport_cap: int | None) -> int:
    """Bytes of prompt that may go inline for a CLI backend.

    Window minus output reserve, in bytes, with a safety margin; never above the transport cap
    when one is configured. Always positive so ``_build_cli_prompt`` keeps spilling to files.
    """
    room_tokens = max(0, int(context_length) - int(max_output_tokens))
    derived = int(room_tokens * BUDGET_BYTES_PER_TOKEN * BUDGET_SAFETY)
    budget = min(derived, transport_cap) if transport_cap else derived
    return max(MIN_BUDGET_BYTES, budget)


def _content_tokens(content) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content.encode("utf-8")) // PREFLIGHT_BYTES_PER_TOKEN
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                total += IMAGE_TOKENS
            elif isinstance(part, dict):
                total += _content_tokens(part.get("text"))
            else:
                total += _content_tokens(part)
        return total
    return 0


def estimate_prompt_tokens(body: dict) -> int:
    """Lower-bound token estimate of a chat request (messages + tools)."""
    total = 0
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        total += 4 + _content_tokens(m.get("content"))
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False).encode("utf-8")) // PREFLIGHT_BYTES_PER_TOKEN
    if body.get("tools"):
        total += len(json.dumps(body["tools"], ensure_ascii=False).encode("utf-8")) // PREFLIGHT_BYTES_PER_TOKEN
    return total


def requested_output_tokens(body: dict) -> int:
    for k in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        n = _positive_int(body.get(k))
        if n:
            return n
    return 0


def check_fits(body: dict, context_length: int) -> dict | None:
    """``None`` if the request fits; otherwise an OpenAI-style ``error`` payload (HTTP 400)."""
    prompt = estimate_prompt_tokens(body)
    wanted_out = requested_output_tokens(body)
    if prompt + wanted_out <= context_length:
        return None
    detail = f"~{prompt} prompt tokens" + (f" + {wanted_out} requested output tokens" if wanted_out else "")
    return {"error": {
        "message": (f"This model's context window is {context_length} tokens, but the request needs at least "
                    f"{detail}. Reduce the messages or the requested output."),
        "type": "invalid_request_error",
        "param": "messages",
        "code": "context_length_exceeded",
    }}
