"""Tests for the model taxonomy: category / subcategory / origin / via."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["WRAPPER_API_KEY"] = "test-key"

import main  # noqa: E402
import taxonomy  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

AUTH = {"Authorization": "Bearer test-key"}


# --- classify(): defaults ---


@pytest.mark.parametrize(
    "model_id,origin",
    [
        ("qwen3.6-14b-a3b-fablevibes", "Alibaba (Qwen)"),
        ("gemma-4-12b-it-heretic", "Google"),
        ("ornith-1.0-9b-heretic-mtp", "DeepReinforce"),
        ("nemotron-3.5-bolt-e4b", "NVIDIA"),
        ("lfm2.5-8b-agent", "Liquid AI"),
        ("k2-horizon-7b-uno-heretic", "IFM (MBZUAI)"),
        ("ternary-bonsai-2-27b-heretic", "PrismML"),
        ("mn-violet-lotus-12b", "FallenMerick"),
    ],
)
def test_local_origin_defaults(model_id, origin):
    info = taxonomy.classify(model_id, kind="local", provider="llama-cuda", args={})
    assert info["category"] == "local"
    assert info["origin"] == origin
    assert info["via"] == "llama-cuda"


@pytest.mark.parametrize(
    "model_id,subcategory",
    [
        ("ornith-1.0-9b-heretic-mtp", "agentic-coding"),
        ("lfm2.5-8b-agent", "agentic-coding"),
        ("mn-violet-lotus-12b", "roleplay"),
        ("k2-horizon-7b-uno-heretic", "reasoning"),
        ("qwen3.6-27b-abliterated", "reasoning"),
        ("gemma-4-12b-it-heretic", "general"),
    ],
)
def test_local_subcategory_defaults(model_id, subcategory):
    info = taxonomy.classify(model_id, kind="local", provider="llama-cuda", args={})
    assert info["subcategory"] == subcategory


def test_cli_models_are_frontier_cli_agent():
    info = taxonomy.classify("claude-opus-5-5", kind="cli", provider="claude")
    assert (info["category"], info["subcategory"], info["origin"]) == ("frontier", "cli-agent", "Anthropic")
    assert info["via"] == "acp:claude"
    info = taxonomy.classify("gemini-4-neon", kind="cli", provider="agy")
    assert info["origin"] == "Google" and info["via"] == "acp:agy"


def test_api_models_are_frontier_api():
    info = taxonomy.classify("glm-5.4", kind="api", provider="zai")
    assert (info["category"], info["subcategory"], info["origin"]) == ("frontier", "api", "Z.ai (Zhipu)")
    assert info["via"] == "zai"


def test_unknown_model_gets_unknown_origin_not_an_error():
    info = taxonomy.classify("brand-new-model", kind="local", provider="llama-cuda", args={})
    assert info["origin"] == "unknown"
    assert info["subcategory"] == "general"


# --- classify(): explicit metadata wins ---


def test_explicit_meta_overrides_defaults():
    meta = {"category": "local", "subcategory": "coding", "origin": "ACME Labs"}
    info = taxonomy.classify("qwen3.5-9b", kind="local", provider="llama-cuda", args={}, meta=meta)
    assert (info["subcategory"], info["origin"]) == ("coding", "ACME Labs")


@pytest.mark.parametrize("bad", ["", "x" * 81, 5, None, ["a"], "line\nbreak"])
def test_invalid_meta_values_fall_back_to_defaults(bad):
    info = taxonomy.classify("gemma-4-12b-it-heretic", kind="local", provider="llama-cuda", args={},
                             meta={"origin": bad, "subcategory": bad, "category": bad})
    assert (info["category"], info["subcategory"], info["origin"]) == ("local", "general", "Google")


# --- endpoints ---


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "scan_registry", lambda: {
        "qwen3.5-9b": {"alias": "qwen3.5-9b", "engine": "llama-cuda", "args": {"ctx_size": 4096}, "meta": {}},
        "mn-violet-lotus-12b": {"alias": "mn-violet-lotus-12b", "engine": "llama-cuda",
                                "args": {"ctx_size": 4096}, "meta": {}},
    })
    monkeypatch.setattr(main, "scan_cli_registry", lambda: {
        "claude-opus-5-5": {"provider": "claude", "context_length": 131072, "meta": {}},
    })
    monkeypatch.setattr(main, "scan_api_registry", lambda: {
        "glm-5.4": {"provider": "zai", "context_length": 200000, "meta": {}},
    })
    return TestClient(main.app)


def test_v1_models_items_carry_taxonomy_fields(client):
    data = client.get("/v1/models", headers=AUTH).json()["data"]
    by_id = {m["id"]: m for m in data}
    assert by_id["qwen3.5-9b"]["category"] == "local"
    assert by_id["qwen3.5-9b"]["origin"] == "Alibaba (Qwen)"
    assert by_id["mn-violet-lotus-12b"]["subcategory"] == "roleplay"
    assert by_id["claude-opus-5-5"]["category"] == "frontier"
    assert by_id["glm-5.4"]["via"] == "zai"
    assert by_id["glm-5.4"]["owned_by"] == "zai"  # existing field untouched


def test_catalog_groups_by_category_and_subcategory(client):
    body = client.get("/v1/catalog", headers=AUTH).json()
    assert body["categories"]["local"]["reasoning"] == ["qwen3.5-9b"]
    assert body["categories"]["local"]["roleplay"] == ["mn-violet-lotus-12b"]
    assert body["categories"]["frontier"]["cli-agent"] == ["claude-opus-5-5"]
    assert body["categories"]["frontier"]["api"] == ["glm-5.4"]
    assert body["origins"]["Anthropic"] == ["claude-opus-5-5"]
    assert body["total"] == 4


def test_catalog_category_filter(client):
    body = client.get("/v1/catalog?category=local", headers=AUTH).json()
    assert list(body["categories"]) == ["local"]
    assert body["total"] == 2


def test_catalog_requires_auth(client):
    assert client.get("/v1/catalog").status_code == 401
