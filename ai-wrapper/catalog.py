"""Live catalog of the CLI-backed models.

cli_providers.toml is only the bootstrap/overrides; what the agents offer today
decides what is published:
- agy: the model list the agent itself reports over ACP (retired models disappear,
  new ones appear with provider defaults);
- claude: each alias (opus/sonnet/haiku) is resolved to the concrete model it points
  at today, and the published id follows it (claude-opus-5-5 -> claude-opus-5-6).
A failed refresh never removes anything: the previous knowledge is kept."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

log = logging.getLogger("ai-wrapper.catalog")


@dataclass
class CatalogState:
    version: int = 0
    refreshed_at: float | None = None
    attempted_at: float | None = None
    agy_models: set[str] | None = None            # advertised over ACP: published automatically
    agy_valid: set[str] = field(default_factory=set)  # also recognised (e.g. `agy models`): keeps pinned entries
    claude_aliases: dict[str, str] = field(default_factory=dict)  # alias -> concrete model id
    errors: dict[str, str] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {"version": self.version, "refreshed_at": self.refreshed_at, "attempted_at": self.attempted_at,
                "ok": not self.errors, "errors": dict(self.errors)}


def _new_agy_entry(template: dict, model_id: str, pdata: dict) -> dict:
    gemini = model_id.startswith("gemini-")
    entry = dict(template)
    entry.update({
        "context_length": int(pdata.get("default_context_length") or 128000),
        "default_effort": "medium" if gemini else None,
        "supports_effort": gemini,
        "supports_vision": gemini,
        "acp_model": None,
    })
    return entry


def apply(parsed: dict[str, dict], providers: dict, state: CatalogState) -> tuple[dict[str, dict], dict[str, str]]:
    """Overlay the live catalog on the static registry. Returns (registry, redirects)
    where redirects maps a retired id to the id that replaced it."""
    out = dict(parsed)
    redirects: dict[str, str] = {}

    if state.agy_models:
        valid = state.agy_models | state.agy_valid
        template = next((e for e in parsed.values() if e["provider"] == "agy"), None)
        for mid in [m for m, e in out.items() if e["provider"] == "agy" and m not in valid]:
            del out[mid]
        if template is not None:
            for mid in sorted(state.agy_models):
                if mid not in out:
                    out[mid] = _new_agy_entry(template, mid, providers.get("agy", {}))

    for alias, real in state.claude_aliases.items():
        for mid in [m for m, e in out.items() if e["provider"] == "claude" and e.get("acp_model") == alias and m != real]:
            out[real] = out.pop(mid)
            redirects[mid] = real
    return out, redirects


def _entry_for(name: str, pdata: dict) -> dict:
    return {"provider": name, "binary": pdata.get("binary"), "fallback_binary": pdata.get("fallback_binary"),
            "acp_adapter": pdata.get("acp_adapter")}


async def refresh(providers: dict, state: CatalogState, *,
                  list_models: Callable[[dict], Awaitable[list[str]]],
                  resolve_alias: Callable[[dict, str], Awaitable[str | None]],
                  list_extra: Callable[[dict], Awaitable[list[str]]] | None = None) -> dict:
    """Refresh the state in place. Returns {"added": [...], "removed": [...]}."""
    before_agy = set(state.agy_models or ())
    before_alias = dict(state.claude_aliases)
    errors: dict[str, str] = {}
    state.attempted_at = time.time()

    agy = providers.get("agy")
    if isinstance(agy, dict):
        try:
            ids = [m for m in await list_models(_entry_for("agy", agy)) if isinstance(m, str) and m]
            if ids:
                state.agy_models = set(ids)
            else:
                errors["agy"] = "the agent reported no models; keeping the previous list"
        except Exception as exc:  # keep what we knew
            errors["agy"] = f"{type(exc).__name__}: {exc}"
        if list_extra is not None and "agy" not in errors:
            try:
                extra = {m for m in await list_extra(_entry_for("agy", agy)) if isinstance(m, str) and m}
                if extra:
                    state.agy_valid = extra
                else:
                    errors["agy:cli"] = "`agy models` reported nothing; keeping the previous list"
            except Exception as exc:
                errors["agy:cli"] = f"{type(exc).__name__}: {exc}"

    claude = providers.get("claude")
    if isinstance(claude, dict):
        aliases = sorted({m.get("acp_model") for m in (claude.get("models") or {}).values()
                          if isinstance(m, dict) and m.get("acp_model")})
        for alias in aliases:
            try:
                real = await resolve_alias(_entry_for("claude", claude), alias)
                if real:
                    state.claude_aliases[alias] = real
                else:
                    errors[f"claude:{alias}"] = "could not resolve the alias; keeping the previous mapping"
            except Exception as exc:
                errors[f"claude:{alias}"] = f"{type(exc).__name__}: {exc}"

    state.errors = errors
    after_agy, after_alias = set(state.agy_models or ()), dict(state.claude_aliases)
    added = sorted((after_agy - before_agy) | {v for k, v in after_alias.items() if before_alias.get(k) != v})
    removed = sorted((before_agy - after_agy) | {v for k, v in before_alias.items() if after_alias.get(k) != v})
    if added or removed or state.refreshed_at is None:
        state.version += 1
    if not errors:
        state.refreshed_at = time.time()
    for key, msg in errors.items():
        log.warning("catalog refresh %s: %s", key, msg)
    if added or removed:
        log.info("catalog changed: added=%s removed=%s", added, removed)
    return {"added": added, "removed": removed}
