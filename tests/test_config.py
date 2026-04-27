"""Tests for app.config."""

import os
from app.config import (
    RouterConfig,
    ModelEntry,
    load_config,
    model_ctx_map,
    model_expense_map,
    model_api_base_map,
    public_context_length,
    _normalize_ollama_api_base,
)


class TestNormalizeApiBase:
    def test_strips_trailing_slash(self):
        assert _normalize_ollama_api_base("http://host:11434/") == "http://host:11434"

    def test_removes_v1_suffix(self):
        assert _normalize_ollama_api_base("http://host:11434/v1") == "http://host:11434"

    def test_no_v1_no_change(self):
        assert _normalize_ollama_api_base("http://host:11434") == "http://host:11434"

    def test_empty_string(self):
        assert _normalize_ollama_api_base("") == ""


class TestRouterConfig:
    def test_defaults(self):
        cfg = RouterConfig()
        assert cfg.public_model_name == "Imbrulo_Equilibrato:latest"
        assert cfg.default_model_ctx == 8192
        assert cfg.classifier_cache_enabled is True
        assert cfg.truncate_enabled is True
        assert cfg.backend_probe_path == "/api/version"
        assert cfg.local_wait_timeout_before_cloud == 30.0
        assert cfg.local_requeue_timeout_after_cloud_failure == 300.0
        assert cfg.cloud_failure_requeue_to_local_enabled is True
        assert cfg.backend_generation_failures_affect_health is False
        assert cfg.enforce_active_threshold is False

    def test_custom_values(self):
        cfg = RouterConfig(public_model_name="MyModel", default_model_ctx=32000)
        assert cfg.public_model_name == "MyModel"
        assert cfg.default_model_ctx == 32000


class TestModelEntry:
    def test_frozen(self):
        m = ModelEntry(name="a", tag="t", api_base="http://x", expense_rank=10, num_ctx=64000)
        assert m.name == "a"
        assert m.num_ctx == 64000


class TestDerivedMaps:
    def test_model_ctx_map(self):
        cfg = RouterConfig(
            models=[
                ModelEntry(name="a", tag="t", api_base="http://x", expense_rank=10, num_ctx=32000),
                ModelEntry(name="b", tag="t", api_base="http://y", expense_rank=999, num_ctx=128000),
            ]
        )
        m = model_ctx_map(cfg)
        assert m == {"a": 32000, "b": 128000}

    def test_model_expense_map(self):
        cfg = RouterConfig(
            models=[
                ModelEntry(name="a", tag="t", api_base="http://x", expense_rank=10, num_ctx=64000),
            ]
        )
        m = model_expense_map(cfg)
        assert m == {"a": 10}

    def test_public_context_length(self):
        cfg = RouterConfig(
            models=[
                ModelEntry(name="a", tag="t", api_base="http://x", expense_rank=10, num_ctx=32000),
                ModelEntry(name="b", tag="t", api_base="http://y", expense_rank=999, num_ctx=128000),
            ]
        )
        assert public_context_length(cfg) == 128000


class TestLoadConfig:
    def test_loads_from_env(self):
        cfg = load_config()
        assert len(cfg.models) >= 3  # model_a, model_b, cloud
        assert cfg.public_model_name
