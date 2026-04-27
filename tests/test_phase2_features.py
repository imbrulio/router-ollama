"""Additional tests for Phase 2 features: classify_prompt, probes, summarizer."""

import asyncio
import concurrent.futures
import json
import os
import pytest

os.environ["ROUTER_METRICS_DB_ENABLED"] = "0"

from app.config import RouterConfig, ModelEntry
from app.routing import RouterService
from app.tokens import TokenCounter
from app.classifiers import ClassifierCache, normalize_classifier_output
from app.backends import BackendHealthStore, BackendSelector, probe_cloud_model_access
from app.state import RouterState, CloudModelStatus
from app.schemas import OllamaMessage
from app.truncation import Truncator, make_transport_summarizer, messages_to_text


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
        metrics_db_enabled=False,
    )


def _make_router_service() -> RouterService:
    config = _make_config()
    token_counter = TokenCounter(high_cost_enabled=False)
    classifier_cache = ClassifierCache(enabled=True, ttl_seconds=60)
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


# -- classify_prompt tests --

class TestClassifyPrompt:
    @pytest.mark.asyncio
    async def test_classify_prompt_cache_hit(self):
        """classify_prompt returns cached result when available."""
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="test query")]

        # Pre-populate cache
        cached_output = normalize_classifier_output({"domain": "code", "difficulty": "normal"})
        svc.classifier_cache.set(msgs, cached_output)

        # Stub transport - should not be called
        class StubTransport:
            async def completion(self, **kwargs):
                raise RuntimeError("should not be called")

        result, thinking = await svc.classify_prompt(msgs, StubTransport(), session_id="s1", request_id="r1")
        assert result["domain"] == "code"
        assert thinking == 0

    @pytest.mark.asyncio
    async def test_classify_prompt_calls_transport(self):
        """classify_prompt calls transport when cache is empty."""
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="debug this python error")]

        classifier_json = json.dumps({
            "difficulty": "normal",
            "domain": "code",
            "subdomain": "python",
            "task": "debug",
            "length_class": "short",
            "requires_long_context": False,
            "requires_high_quality": False,
            "needs_strictness": True,
        })

        class FakeTransport:
            async def completion(self, model, messages, **kwargs):
                class FakeChoice:
                    message = {"content": classifier_json}
                class FakeResp:
                    choices = [FakeChoice()]
                return FakeResp()

        result, thinking = await svc.classify_prompt(msgs, FakeTransport(), session_id="s1", request_id="r1")
        assert result["domain"] == "code"
        assert result["subdomain"] == "python"
        assert result["needs_strictness"] is True
        assert thinking > 0

        # Verify it was cached
        cached = svc.classifier_cache.get(msgs)
        assert cached is not None
        assert cached["domain"] == "code"

    @pytest.mark.asyncio
    async def test_classify_prompt_handles_transport_error(self):
        """classify_prompt returns defaults when transport fails."""
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="hello")]

        class FailingTransport:
            async def completion(self, **kwargs):
                raise ConnectionError("backend down")

        result, thinking = await svc.classify_prompt(msgs, FailingTransport(), session_id="s1", request_id="r1")
        assert result["domain"] == "general"  # default
        # thinking_tokens includes prompt tokens even on error (matching archive behavior)
        assert isinstance(thinking, int)


# -- choose_model with llm_classifier --

class TestChooseModelWithClassifier:
    def test_llm_classifier_routes_high_quality_to_cloud(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="simple question")]
        cls_result = normalize_classifier_output({
            "domain": "general",
            "requires_high_quality": True,
        })
        chosen, thinking, cls = svc.choose_model(
            msgs, session_id="s1", request_id="r1", prompt_tokens=10, stream=False,
            llm_classifier=(cls_result, 50),
        )
        assert chosen == "cloud"
        assert cls.get("reason") == "llm_classifier_to_cloud"

    def test_llm_classifier_routes_math_to_cloud(self):
        svc = _make_router_service()
        msgs = [OllamaMessage(role="user", content="prove this theorem")]
        cls_result = normalize_classifier_output({"domain": "math"})
        chosen, thinking, cls = svc.choose_model(
            msgs, session_id="s1", request_id="r1", prompt_tokens=10, stream=False,
            llm_classifier=(cls_result, 100),
        )
        assert chosen == "cloud"

    def test_llm_classifier_local_when_no_high_quality(self):
        svc = _make_router_service()
        # Use a message that does NOT trigger preclassify (no code/stacktrace/diff keywords)
        msgs = [OllamaMessage(role="user", content="what is the weather like today")]
        cls_result = normalize_classifier_output({
            "domain": "general",
            "requires_high_quality": False,
        })
        chosen, thinking, cls = svc.choose_model(
            msgs, session_id="s1", request_id="r1", prompt_tokens=10, stream=False,
            llm_classifier=(cls_result, 30),
        )
        assert chosen in ["local-a", "local-b"]
        assert cls.get("reason") == "llm_classifier_local"

    def test_llm_classifier_ignored_when_preclassify_hits(self):
        """When preclassify returns code domain, llm_classifier is not used for routing."""
        svc = _make_router_service()
        # Use a message that triggers preclassify (has stacktrace + diff)
        msgs = [OllamaMessage(role="user", content="Traceback (most recent call last):\n  File 'test.py', line 1\ndiff --git a/foo b/bar")]
        cls_result = normalize_classifier_output({"domain": "math", "requires_high_quality": True})
        chosen, thinking, cls = svc.choose_model(
            msgs, session_id="s1", request_id="r1", prompt_tokens=10, stream=False,
            llm_classifier=(cls_result, 100),
        )
        # Preclassify detects code → local routing, llm_classifier is bypassed
        assert chosen in ["local-a", "local-b"]


# -- probe_cloud_model_access --

class TestProbeCloudModelAccess:
    def test_probe_returns_status_dict(self, monkeypatch):
        import requests

        def fake_get(url, timeout):
            raise requests.ConnectionError("cloud down")

        monkeypatch.setattr(requests, "get", fake_get)

        status = probe_cloud_model_access(
            model_tag="kimi-k2.6:cloud",
            api_base="http://localhost:11435",
        )
        assert "ok" in status
        assert "checked_at" in status
        assert "model_tag" in status
        assert status["ok"] is False

    def test_probe_updates_cloud_status(self, monkeypatch):
        import requests

        class FakeResponse:
            status_code = 200
            text = ""

        def fake_get(url, timeout):
            return FakeResponse()

        monkeypatch.setattr(requests, "get", fake_get)

        cs = CloudModelStatus()
        probe_cloud_model_access(
            model_tag="kimi-k2.6:cloud",
            api_base="http://localhost:11435",
            cloud_status=cs,
        )
        snap = cs.snapshot()
        assert snap["checked_at"] > 0
        assert isinstance(snap["ok"], bool)


# -- make_transport_summarizer --

class TestMakeTransportSummarizer:
    def test_creates_callable(self):
        class StubTransport:
            pass
        summarizer = make_transport_summarizer(StubTransport())
        assert callable(summarizer)

    def test_summarizer_handles_transport_error(self):
        class FailingTransport:
            async def completion(self, **kwargs):
                raise ConnectionError("down")
        summarizer = make_transport_summarizer(FailingTransport())
        dropped = [OllamaMessage(role="user", content="test conversation content")]
        result = summarizer(dropped, 1200)
        # Should return error string, not None
        assert isinstance(result, str)
        assert "unavailable" in result.lower() or "error" in result.lower()

    def test_summarizer_error_diag_does_not_duplicate_request_ids(self):
        class FailingTransport:
            async def completion(self, **kwargs):
                raise TimeoutError("summary timeout")

        captured = []

        def emit_diag(event, **kwargs):
            captured.append((event, kwargs))

        def wrapped_diag(event, **kwargs):
            emit_diag(event, session_id="outer-session", request_id="outer-request", **kwargs)

        summarizer = make_transport_summarizer(
            FailingTransport(),
            emit_diag=wrapped_diag,
            session_id="inner-session",
            request_id="inner-request",
        )
        dropped = [OllamaMessage(role="user", content="test conversation content")]

        result = summarizer(dropped, 1200)

        assert result == "Summary unavailable (summarization error)."
        assert captured == [
            (
                "trunc_summary_error",
                {
                    "session_id": "outer-session",
                    "request_id": "outer-request",
                    "error": "summary timeout",
                },
            )
        ]

    def test_summarizer_timeout_cancels_executor_without_waiting(self, monkeypatch):
        class SlowTransport:
            async def completion(self, **kwargs):
                return None

        state = {}

        class FakeLoop:
            def is_running(self):
                return True

        class FakeFuture:
            def __init__(self, coro):
                self._coro = coro

            def result(self, timeout):
                state["timeout"] = timeout
                raise concurrent.futures.TimeoutError()

            def cancel(self):
                state["cancelled"] = True
                self._coro.close()
                return True

        class FakeExecutor:
            def __init__(self, max_workers=1):
                state["max_workers"] = max_workers

            def submit(self, fn, coro):
                state["submit_fn"] = fn
                future = FakeFuture(coro)
                state["future"] = future
                return future

            def shutdown(self, wait=True, cancel_futures=False):
                state["shutdown"] = {
                    "wait": wait,
                    "cancel_futures": cancel_futures,
                }

        captured = []

        monkeypatch.setattr(asyncio, "get_running_loop", lambda: FakeLoop())
        monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", FakeExecutor)

        summarizer = make_transport_summarizer(
            SlowTransport(),
            emit_diag=lambda event, **kwargs: captured.append((event, kwargs)),
        )
        dropped = [OllamaMessage(role="user", content="test conversation content")]

        result = summarizer(dropped, 1200)

        assert result == "Summary unavailable (summarization error)."
        assert state["max_workers"] == 1
        assert state["timeout"] == 30.0
        assert state["cancelled"] is True
        assert state["shutdown"] == {"wait": False, "cancel_futures": True}
        assert captured == [
            (
                "trunc_summary_error",
                {"error": "summary timeout after 30.0 seconds"},
            )
        ]
