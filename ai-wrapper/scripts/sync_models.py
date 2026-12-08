#!/usr/bin/env python3
"""Keep Gentle Shell and Hermes in step with the models ai-wrapper publishes.

ai-wrapper is the source of truth: local models are discovered from the models
directory, agy/claude models from the agents themselves. This script copies that list
into the two consumers that keep a static copy:

* Gentle Shell: the ``ai-wrapper`` provider in ``~/.gentle-shell/agent/models.json``
* Hermes: the ``ai-wrapper`` entry of ``custom_providers`` in ``~/.hermes/config.yaml``

Only those two model lists are touched. When the Hermes list changes, Hermes is
restarted (it reads providers at startup) unless ``--no-restart`` is given.
It never writes anything if the wrapper cannot be reached or reports no models.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PROVIDER = "ai-wrapper"
HERMES_MIN_CONTEXT = 64_000  # Hermes refuses models below this window
LABELS = {"agy": "AGY", "claude": "Claude Code"}


# --------------------------------------------------------------------------- wrapper
def fetch_models(base_url: str, key: str, refresh: bool = True) -> list[dict]:
    headers = {"Authorization": f"Bearer {key}"}
    if refresh:  # make the wrapper ask the agents now; failure is not fatal
        try:
            urllib.request.urlopen(urllib.request.Request(
                f"{base_url}/admin/catalog/refresh", data=b"", headers=headers, method="POST"), timeout=240).read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"warning: catalog refresh failed ({exc}); using the current list", file=sys.stderr)
    with urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/models", headers=headers), timeout=30) as resp:
        data = json.load(resp)
    models = [m for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
    if not models:
        raise RuntimeError("the wrapper reported no models; refusing to touch anything")
    return models


# --------------------------------------------------------------------------- Gentle Shell
def _display_name(model: dict) -> str:
    label = LABELS.get(str(model.get("owned_by")), "Local")
    return f"{model['id']} ({label})"


def _max_tokens(ctx: int) -> int:
    return max(4096, min(16384, ctx // 8))


def build_gentle_shell_models(existing: list[dict], wrapper: list[dict]) -> list[dict]:
    """Existing entries keep their order and custom fields (e.g. a nicer name);
    ids the wrapper no longer offers are dropped and new ones appended."""
    by_id = {m["id"]: m for m in existing if isinstance(m, dict) and "id" in m}
    wanted = {m["id"]: m for m in wrapper}
    out: list[dict] = []
    for mid in [i for i in by_id if i in wanted] + [i for i in wanted if i not in by_id]:
        w, old = wanted[mid], dict(by_id.get(mid, {}))
        ctx = int(w.get("context_length") or old.get("contextWindow") or 32768)
        old.setdefault("id", mid)
        old.setdefault("name", _display_name(w))
        old["reasoning"] = bool(w.get("supports_reasoning", old.get("reasoning", False)))
        old["input"] = ["text", "image"] if w.get("supports_vision") else ["text"]
        old["contextWindow"] = ctx
        old.setdefault("maxTokens", _max_tokens(ctx))
        out.append(old)
    return out


def sync_gentle_shell(path: Path, wrapper: list[dict], dry: bool) -> dict:
    import copy
    doc = json.loads(path.read_text())
    provider = doc["providers"][PROVIDER]
    original = copy.deepcopy(provider.get("models", []))
    before = [m["id"] for m in original]
    provider["models"] = build_gentle_shell_models(original, wrapper)
    after = [m["id"] for m in provider["models"]]
    changed = provider["models"] != original
    if changed and not dry:
        _atomic_write(path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return {"changed": changed, "added": sorted(set(after) - set(before)), "removed": sorted(set(before) - set(after))}


# --------------------------------------------------------------------------- Hermes
def _provider_block(lines: list[str]) -> tuple[int, int]:
    """(start, end) line indexes of the ai-wrapper entry inside custom_providers."""
    start = next((i for i, l in enumerate(lines) if re.fullmatch(rf"  - name: {re.escape(PROVIDER)}\s*", l)), None)
    if start is None:
        raise RuntimeError(f"custom provider {PROVIDER!r} not found in the Hermes config")
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].strip() and (len(lines[i]) - len(lines[i].lstrip())) <= 2:  # next list item or top-level key
            end = i
            break
    return start, end


def build_hermes_models(existing: dict, wrapper: list[dict]) -> tuple[dict, list[str]]:
    """Returns (models, skipped): models below Hermes' minimum window cannot run there."""
    out: dict = {}
    skipped: list[str] = []
    for w in wrapper:
        ctx = int(w.get("context_length") or 0)
        if ctx and ctx < HERMES_MIN_CONTEXT:
            skipped.append(w["id"])
            continue
        entry = dict(existing.get(w["id"]) or {})
        if ctx:
            entry["context_length"] = ctx
        out[w["id"]] = entry
    return out, skipped


def render_hermes_models(models: dict) -> list[str]:
    lines = ["    models:\n"]
    for mid, entry in models.items():
        if entry:
            lines.append(f"      {mid}:\n")
            lines += [f"        {k}: {v}\n" for k, v in entry.items()]
        else:
            lines.append(f"      {mid}: {{}}\n")
    return lines


def rewrite_hermes_config(text: str, wrapper: list[dict]) -> tuple[str, dict]:
    import yaml  # PyYAML is only needed here, for validation and reading the current block

    lines = text.splitlines(keepends=True)
    start, end = _provider_block(lines)
    m_idx = next((i for i in range(start, end) if re.fullmatch(r"    models:\s*", lines[i])), None)
    if m_idx is None:
        raise RuntimeError("the ai-wrapper entry has no 'models:' block")
    m_end = end
    for i in range(m_idx + 1, end):
        if lines[i].strip() and (len(lines[i]) - len(lines[i].lstrip())) <= 4:
            m_end = i
            break
    current = next(p for p in (yaml.safe_load(text).get("custom_providers") or []) if p.get("name") == PROVIDER)
    existing_models = current.get("models") or {}
    models, skipped = build_hermes_models(existing_models, wrapper)
    new_text = "".join(lines[:m_idx] + render_hermes_models(models) + lines[m_end:])

    parsed = yaml.safe_load(new_text)  # never write a file that does not parse
    entry = next(p for p in parsed["custom_providers"] if p.get("name") == PROVIDER)
    if list(entry["models"]) != list(models):
        raise RuntimeError("validation failed: rewritten model list does not match")
    before, after = list(existing_models), list(models)
    return new_text, {"changed": new_text != text, "added": sorted(set(after) - set(before)),
                      "removed": sorted(set(before) - set(after)), "skipped": skipped}


def sync_hermes(path: Path, wrapper: list[dict], dry: bool) -> dict:
    new_text, report = rewrite_hermes_config(path.read_text(), wrapper)
    if report["changed"] and not dry:
        _atomic_write(path, new_text)
    return report


def restart_hermes(cache_file: Path) -> None:
    if cache_file.exists():  # the model picker cache would hide the new list
        cache_file.rename(cache_file.with_name(cache_file.name + ".bak-sync"))
    subprocess.run(["systemctl", "--user", "restart", "hermes.service"], check=True, timeout=120)


# --------------------------------------------------------------------------- misc
def _atomic_write(path: Path, content: str) -> None:
    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main(argv: list[str] | None = None) -> int:
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=os.getenv("WRAPPER_URL", "http://localhost:5128"))
    ap.add_argument("--gentle-shell", type=Path, default=home / ".gentle-shell/agent/models.json")
    ap.add_argument("--hermes", type=Path, default=home / ".hermes/config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    ap.add_argument("--no-restart", action="store_true", help="do not restart Hermes after changing its config")
    ap.add_argument("--no-refresh", action="store_true", help="do not ask the wrapper to re-query the agents first")
    args = ap.parse_args(argv)

    key = os.getenv("WRAPPER_API_KEY") or json.loads(args.gentle_shell.read_text())["providers"][PROVIDER]["apiKey"]
    wrapper = fetch_models(args.url, key, refresh=not args.no_refresh)
    print(f"wrapper offers {len(wrapper)} models")

    gs = sync_gentle_shell(args.gentle_shell, wrapper, args.dry_run)
    hm = sync_hermes(args.hermes, wrapper, args.dry_run)
    for name, rep in (("gentle-shell", gs), ("hermes", hm)):
        print(f"{name}: {'CHANGED' if rep['changed'] else 'up to date'}"
              + (f" +{rep['added']}" if rep["added"] else "") + (f" -{rep['removed']}" if rep["removed"] else ""))
    if hm.get("skipped"):
        print(f"hermes: skipped (window < {HERMES_MIN_CONTEXT // 1000}K, Hermes cannot run them): {hm['skipped']}")
    if hm["changed"] and not args.dry_run and not args.no_restart:
        restart_hermes(args.hermes.parent / "provider_models_cache.json")
        print("hermes: restarted to load the new model list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
