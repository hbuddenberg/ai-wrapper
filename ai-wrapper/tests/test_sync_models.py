import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sync_models as sm  # noqa: E402

WRAPPER = [
    {"id": "gemma", "owned_by": "llama-cuda", "context_length": 65536, "supports_reasoning": True, "supports_vision": True},
    {"id": "qwen-small", "owned_by": "llama-tom", "context_length": 32768, "supports_reasoning": True, "supports_vision": False},
    {"id": "gemini-4-hydrogen", "owned_by": "agy", "context_length": 1048576, "supports_reasoning": True, "supports_vision": True},
    {"id": "claude-opus-5-6", "owned_by": "claude", "context_length": 200000, "supports_reasoning": True, "supports_vision": True},
]

HERMES = """\
# my comment
model:
  default: glm
custom_providers:
  - name: Api.z.ai
    base_url: https://api.z.ai
    models:
      glm-5: {}
  - name: ai-wrapper
    base_url: http://host.containers.internal:5128/v1
    api_key: sk-secret
    models:
      gemma:
        context_length: 65536
      old-gone-model:
        context_length: 99999
      claude-opus-5-5:
        context_length: 200000
group_sessions_per_user: true
"""


def test_gentle_shell_adds_drops_and_keeps_custom_fields(tmp_path):
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"providers": {"ai-wrapper": {"apiKey": "k", "models": [
        {"id": "gemma", "name": "Mi Gemma", "reasoning": True, "input": ["text"], "contextWindow": 1, "maxTokens": 777},
        {"id": "claude-opus-5-5", "name": "old", "reasoning": True, "input": ["text"], "contextWindow": 1, "maxTokens": 1}]}}}))
    rep = sm.sync_gentle_shell(f, WRAPPER, dry=False)
    models = {m["id"]: m for m in json.loads(f.read_text())["providers"]["ai-wrapper"]["models"]}
    assert rep["added"] == ["claude-opus-5-6", "gemini-4-hydrogen", "qwen-small"] and rep["removed"] == ["claude-opus-5-5"]
    assert models["gemma"]["name"] == "Mi Gemma" and models["gemma"]["maxTokens"] == 777  # user fields survive
    assert models["gemma"]["contextWindow"] == 65536 and models["gemma"]["input"] == ["text", "image"]
    assert models["claude-opus-5-6"]["name"] == "claude-opus-5-6 (Claude Code)"
    assert json.loads(f.read_text())["providers"]["ai-wrapper"]["apiKey"] == "k"


def test_gentle_shell_dry_run_and_idempotence(tmp_path):
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"providers": {"ai-wrapper": {"models": []}}}))
    before = f.read_text()
    assert sm.sync_gentle_shell(f, WRAPPER, dry=True)["changed"] and f.read_text() == before
    sm.sync_gentle_shell(f, WRAPPER, dry=False)
    assert sm.sync_gentle_shell(f, WRAPPER, dry=False)["changed"] is False


def test_hermes_only_the_model_list_changes_and_small_windows_are_skipped():
    new, rep = sm.rewrite_hermes_config(HERMES, WRAPPER)
    doc = yaml.safe_load(new)
    wrapper_entry = next(p for p in doc["custom_providers"] if p["name"] == "ai-wrapper")
    assert list(wrapper_entry["models"]) == ["gemma", "gemini-4-hydrogen", "claude-opus-5-6"]
    assert wrapper_entry["models"]["gemini-4-hydrogen"]["context_length"] == 1048576
    assert rep["skipped"] == ["qwen-small"] and rep["removed"] == ["claude-opus-5-5", "old-gone-model"]
    assert wrapper_entry["api_key"] == "sk-secret" and wrapper_entry["base_url"].endswith(":5128/v1")
    # everything outside that list is byte-for-byte the same, comments included
    assert new.startswith("# my comment\nmodel:\n  default: glm\ncustom_providers:\n  - name: Api.z.ai")
    assert new.endswith("group_sessions_per_user: true\n") and "      glm-5: {}\n" in new


def test_hermes_idempotent():
    once, _ = sm.rewrite_hermes_config(HERMES, WRAPPER)
    twice, rep = sm.rewrite_hermes_config(once, WRAPPER)
    assert twice == once and rep["changed"] is False


def test_hermes_missing_provider_is_an_error_not_a_write(tmp_path):
    with pytest.raises(RuntimeError):
        sm.rewrite_hermes_config("custom_providers:\n  - name: other\n    models: {}\n", WRAPPER)


def test_empty_wrapper_list_is_refused(monkeypatch):
    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""
        def __iter__(self): return iter(())
    monkeypatch.setattr(sm.urllib.request, "urlopen", lambda *a, **k: R())
    monkeypatch.setattr(sm.json, "load", lambda r: {"data": []})
    with pytest.raises(RuntimeError):
        sm.fetch_models("http://x", "k", refresh=False)
