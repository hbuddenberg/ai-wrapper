"""Model taxonomy: where a model runs (category), what it is for (subcategory),
who originally made it (origin) and how it is reached (via).

Explicit metadata in the config wins; everything else is derived from the model
id, the backend kind and the provider. Unknown models never raise: they get
origin "unknown" and subcategory "general"."""
from __future__ import annotations

import re

META_KEYS = ("category", "subcategory", "origin")
_MAX_META_LEN = 80

# (regex on model id, origin). First match wins.
_ORIGINS: list[tuple[str, str]] = [
    (r"^claude", "Anthropic"),
    (r"^gemini", "Google"),
    (r"^gemma", "Google"),
    (r"^glm", "Z.ai (Zhipu)"),
    (r"^qwen", "Alibaba (Qwen)"),
    (r"^ornith", "DeepReinforce"),
    (r"^nemotron", "NVIDIA"),
    (r"^lfm", "Liquid AI"),
    (r"^k2-", "IFM (MBZUAI)"),
    (r"bonsai", "PrismML"),
    (r"violet-lotus", "FallenMerick"),
]

# Local models only. First match wins; no match -> "general".
_LOCAL_SUBCATEGORIES: list[tuple[str, str]] = [
    (r"agent|coder|^ornith", "agentic-coding"),
    (r"violet-lotus|roleplay|(^|-)rp(-|$)", "roleplay"),
    (r"^k2-|^qwen3\.[56]", "reasoning"),
]


def _clean(value) -> str | None:
    """A usable metadata string, or None (the caller then falls back to a default)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > _MAX_META_LEN or not value.isprintable():
        return None
    return value


def _first_match(table: list[tuple[str, str]], model_id: str, default: str) -> str:
    low = model_id.lower()
    for pattern, result in table:
        if re.search(pattern, low):
            return result
    return default


def classify(model_id: str, *, kind: str, provider: str,
             args: dict | None = None, meta: dict | None = None) -> dict:
    """Return {"category", "subcategory", "origin", "via"} for one model.

    kind: "local" (GGUF engine), "cli" (agent over ACP) or "api" (OpenAI-compatible upstream).
    provider: engine name for local models, provider name otherwise."""
    meta = meta or {}
    if kind == "local":
        category, subcategory = "local", _first_match(_LOCAL_SUBCATEGORIES, model_id, "general")
        via = provider
    elif kind == "cli":
        category, subcategory, via = "frontier", "cli-agent", f"acp:{provider}"
    else:
        category, subcategory, via = "frontier", "api", provider
    return {
        "category": _clean(meta.get("category")) or category,
        "subcategory": _clean(meta.get("subcategory")) or subcategory,
        "origin": _clean(meta.get("origin")) or _first_match(_ORIGINS, model_id, "unknown"),
        "via": via,
    }


def meta_from(*tables) -> dict:
    """Pick the taxonomy keys out of config tables; earlier tables win."""
    out: dict = {}
    for table in tables:
        if not isinstance(table, dict):
            continue
        for key in META_KEYS:
            if key in table and key not in out:
                out[key] = table[key]
    return out


def group(items: list[dict], category: str | None = None) -> dict:
    """Group already-classified model items for the /v1/catalog view."""
    categories: dict[str, dict[str, list[str]]] = {}
    origins: dict[str, list[str]] = {}
    total = 0
    for item in items:
        if category and item["category"] != category:
            continue
        categories.setdefault(item["category"], {}).setdefault(item["subcategory"], []).append(item["id"])
        origins.setdefault(item["origin"], []).append(item["id"])
        total += 1
    return {"categories": categories, "origins": origins, "total": total}
