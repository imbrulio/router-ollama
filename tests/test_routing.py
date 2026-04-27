"""Tests for app.routing."""

import os
from app.config import RouterConfig, ModelEntry
from app.routing import RouterService
from app.tokens import TokenCounter
from app.classifiers import ClassifierCache
from app.backends import BackendHealthStore, BackendSelector
from app.state import RouterState
from app.schemas import OllamaMessage


def _make_config() -> RouterConfig:
    return RouterConfig(
        public_model_name="TestRouter:latest",
        models=[
            ModelEntry(name="local-a", tag="qwen3.6:27b", api_base="http://localhost:11434", expense_rank=10, num_ctx=64000),
            ModelEntry(name="local-b", tag="qwen3.6:27b", api_base="http://localhost:11435", expense_rank=11, num_ctx=64000),
            ModelEntry(name="cloud", tag="kimi-k2.6:cloud", api_base="http://localhost:11435", expense_rank=999, num_ctx=128000),
        ],
        local_backend_models=["local-a", "local-b"],
        cloud_model_name="cloud",
        smart_model_trigger_phrase="use the smart model",
        complex_prompt_tokens=128000,
        large_prompt_tokens=200000,
        metrics_db_enabled=False,
    )


def _make_router_service() -> RouterService:
    config = _make_config()
    token_counter = TokenCounter(high_cost_enabled=False)
    classifier_cache = ClassifierCache(enabled=True)
    health_store = BackendHealthStore()
    active_models = {"local-a": {"active": 0, "last_used": 0.0}, "local-b": {"active": 0, "last_used": 0.0}}
    backend_selector = BackendSelector(
        health_store=health_store,
        active_models=active_models,
        active_threshold=2,
    )
    router_state = RouterState(hostname="test", pid=1, start_time=0.0)
    return RouterService(
        config=config,
        token_counter=token_counter,
        classifier_cache=classifier_cache,
        health_store=health_store,
        backend_selector=backend_selector,
        state=router_state,
    )


class TestNormalizeRequestedModel:
    def test_empty_name_maps_to_router(self):
        svc = _make_router_service()
        assert svc.normalize_requested_model("") == "__router__"

    def test_public_name_maps_to_router(self):
        svc = _make_router_service()
        assert svc.normalize_requested_model("TestRouter:latest") == "__router__"

    def test_public_name_maps_to_router_case_insensitively(self):
        svc = _make_router_service()
        assert svc.normalize_requested_model("testrouter:latest") == "__router__"

    def test_public_name_maps_to_router_with_separator_variants(self):
        config = _make_config()
        config.public_model_name = "Imbrulo_Equilibrato:latest"
        svc = RouterService(
            config=config,
            token_counter=TokenCounter(high_cost_enabled=False),
            classifier_cache=ClassifierCache(enabled=True),
            health_store=BackendHealthStore(),
            backend_selector=BackendSelector(
                health_store=BackendHealthStore(),
                active_models={"local-a": {"active": 0, "last_used": 0.0}, "local-b": {"active": 0, "last_used": 0.0}},
                active_threshold=2,
            ),
            state=RouterState(hostname="test", pid=1, start_time=0.0),
        )
        assert svc.normalize_requested_model("imbrulo-equilibrato:latest") == "__router__"

    def test_other_name_unchanged(self):
        svc = _make_router_service()
        svc.config.honor_client_model = True
        assert svc.normalize_requested_model("some-other-model") == "some-other-model"

    def test_unknown_name_maps_to_router_when_client_override_disabled(self):
        svc = _make_router_service()
        assert svc.normalize_requested_model("some-other-model") == "__router__"

    def test_known_internal_model_stays_explicit_when_client_override_disabled(self):
        svc = _make_router_service()
        assert svc.normalize_requested_model("local-a") == "local-a"


class TestMaybeEscalateForContext:
    def test_no_escalation_within_budget(self):
        svc = _make_router_service()
        chosen, info = svc.maybe_escalate_for_context("local-a", prompt_tokens=1000)
        assert chosen == "local-a"
        assert info["escalated"] is False

    def test_escalation_exceeds_local_context(self):
        svc = _make_router_service()
        chosen, info = svc.maybe_escalate_for_context("local-a", prompt_tokens=100000)
        assert chosen == "cloud"
        assert info["escalated"] is True

    def test_cloud_model_not_escalated(self):
        svc = _make_router_service()
        chosen, info = svc.maybe_escalate_for_context("cloud", prompt_tokens=100000)
        assert chosen == "cloud"
        assert info["escalated"] is False


class TestLooksComplexOrLarge:
    def test_short_prompt_not_complex(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="Hello")]
        result, debug = svc.looks_complex_or_large(msgs, prompt_tokens=100)
        assert result is False

    def test_large_prompt_tokens(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="x" * 100)]
        result, debug = svc.looks_complex_or_large(msgs, prompt_tokens=300000)
        assert result is True


class TestChooseModel:
    def test_smart_trigger_routes_to_cloud(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="Please use the smart model for this analysis")]
        chosen, thinking, cls = svc.choose_model(msgs, session_id="s1", request_id="r1", prompt_tokens=100, stream=False)
        assert chosen == "cloud"

    def test_general_short_prompt_routes_local(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="Hello, how are you?")]
        chosen, thinking, cls = svc.choose_model(msgs, session_id="s1", request_id="r1", prompt_tokens=10, stream=False)
        assert chosen in ["local-a", "local-b"]
