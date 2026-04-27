"""Regression tests for app.ollama_api transport handlers."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.backends import BackendHealthStore
from app.ollama_api import _handle_nonstream, _iter_ndjson_stream, _merge_request_options
from app.state import RouterState
from app.transport import LiteLLMTransport


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        model_timeout_seconds=180.0,
        local_nonstream_timeout=60.0,
        local_stream_timeout=180.0,
        local_wait_timeout_before_cloud=30.0,
        local_requeue_timeout_after_cloud_failure=300.0,
        cloud_nonstream_timeout=180.0,
        cloud_stream_timeout=180.0,
        cloud_failure_requeue_to_local_enabled=True,
        backend_generation_failures_affect_health=False,
        native_ollama_tools_nonstream_enabled=True,
        native_ollama_tools_stream_enabled=True,
    )


def _router_state() -> RouterState:
    return RouterState(hostname="testhost", pid=123, start_time=1.0)


def _fake_choice_response(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


class TestRequestOptions:
    def test_merge_request_options_preserves_backend_num_ctx(self):
        merged = _merge_request_options(
            model_num_ctx=64000,
            request_options={"temperature": 0.1, "session_id": "sess-1"},
        )

        assert merged == {
            "num_ctx": 64000,
            "temperature": 0.1,
            "session_id": "sess-1",
        }

    def test_merge_request_options_allows_explicit_num_ctx_override(self):
        merged = _merge_request_options(
            model_num_ctx=64000,
            request_options={"num_ctx": 32000, "top_p": 0.9},
        )

        assert merged == {"num_ctx": 32000, "top_p": 0.9}


class TestHandleNonstream:
    @pytest.mark.asyncio
    async def test_local_timeout_falls_back_directly_to_cloud_without_poisoning_health(self):
        calls = []
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)

        class FakeTransport:
            async def completion(self, model, messages, *, extra=None, timeout=180.0):
                calls.append((model, timeout))
                if model == "local-a":
                    raise TimeoutError("local-a timed out after waiting")
                return _fake_choice_response("cloud succeeded")

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class SelectorShouldNotRun:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                raise AssertionError("timeout fallback should bypass local retry selector")

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=health_store,
            backend_selector=SelectorShouldNotRun(),
            router_state=router_state,
            model="local-a",
            messages=[{"role": "user", "content": "hi"}],
            extra={"timeout": 180.0},
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=3,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: None,
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 200
        assert body["model"] == "cloud"
        assert body["message"]["content"] == "cloud succeeded"
        assert calls == [("local-a", 30.0), ("cloud", 180.0)]
        assert health_store.snapshot("local-a", stream=False)["fail_count"] == 0
        assert health_store.snapshot("local-a", stream=False)["unhealthy_until"] == 0.0

    @pytest.mark.asyncio
    async def test_retry_uses_nonstream_health_bucket(self):
        calls = []
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)

        class FakeTransport:
            async def completion(self, model, messages, *, extra=None, timeout=180.0):
                calls.append(("completion", model, timeout))
                if model == "local-a":
                    raise RuntimeError("local-a unavailable")
                return _fake_choice_response("retry succeeded")

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class CapturingSelector:
            def __init__(self):
                self.stream_args = []

            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                self.stream_args.append(stream)
                return "local-b", "retry_other_local_backend"

        selector = CapturingSelector()
        diag_events = []

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=health_store,
            backend_selector=selector,
            router_state=router_state,
            model="local-a",
            messages=[{"role": "user", "content": "hi"}],
            extra={"timeout": 10.0},
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=3,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 200
        assert body["model"] == "local-b"
        assert body["message"]["content"] == "retry succeeded"
        assert selector.stream_args == [False]
        assert router_state.active_models.active_count("local-a") == 0
        assert router_state.active_models.active_count("local-b") == 0
        assert any(event == "backend_retry" for event, _ in diag_events)

    @pytest.mark.asyncio
    async def test_cloud_failure_requeues_to_least_active_local_with_longer_budget(self):
        calls = []
        router_state = _router_state()
        router_state.active_models._models.update({
            "local-a": {"active": 2, "last_used": 200.0},
            "local-b": {"active": 0, "last_used": 100.0},
        })
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        diag_events = []

        class FakeTransport:
            async def completion(self, model, messages, *, extra=None, timeout=180.0):
                calls.append((model, timeout))
                if model == "local-a":
                    raise TimeoutError("local-a timed out after waiting")
                if model == "cloud":
                    raise RuntimeError("session usage limit reached")
                return _fake_choice_response("local requeue succeeded")

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class Selector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                return "cloud", "local_wait_budget_exceeded"

            def choose_local(self, *, stream, local_models, cloud_model):
                return "local-b", {"reason": "least_active_healthy", "selected_active": 0}

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=health_store,
            backend_selector=Selector(),
            router_state=router_state,
            model="local-a",
            messages=[{"role": "user", "content": "hi"}],
            extra={"timeout": 180.0},
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=3,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 200
        assert body["model"] == "local-b"
        assert body["message"]["content"] == "local requeue succeeded"
        assert calls == [("local-a", 30.0), ("cloud", 180.0), ("local-b", 300.0)]
        assert [event for event, _ in diag_events].count("cloud_fallback") == 1
        assert [event for event, _ in diag_events].count("cloud_unavailable") == 1
        requeues = [payload for event, payload in diag_events if event == "local_requeue"]
        assert len(requeues) == 1
        assert requeues[0]["retry_model"] == "local-b"
        assert requeues[0]["wait_budget_seconds"] == 300.0

    @pytest.mark.asyncio
    async def test_native_ollama_nonstream_tool_calls_are_preserved(self):
        class FakeTransport:
            async def completion(self, model, messages, *, extra=None, timeout=180.0):
                return {
                    "model": "local-a",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_weather_1",
                                "function": {
                                    "index": 0,
                                    "name": "get_weather",
                                    "arguments": {"location": "Tokyo"},
                                },
                            }
                        ],
                    },
                    "done": True,
                    "done_reason": "stop",
                }

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0),
            backend_selector=None,
            router_state=_router_state(),
            model="local-a",
            messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
            extra={"timeout": 180.0},
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=6,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: None,
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 200
        assert body["message"]["content"] == ""
        assert body["done_reason"] == "tool_calls"
        assert body["message"]["tool_calls"] == [
            {
                "id": "call_weather_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location":"Tokyo"}',
                },
            }
        ]

    @pytest.mark.asyncio
    async def test_nonstream_tools_use_native_ollama_chat_when_enabled(self):
        calls = []

        class FakeTransport:
            async def completion(self, model, messages, *, extra=None, timeout=180.0):
                raise AssertionError("tool calls should bypass LiteLLM completion")

            async def native_chat(self, model, messages, *, extra=None, timeout=180.0):
                calls.append((model, timeout, extra.get("tools")))
                return {
                    "model": "local-a",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_weather_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"location": "Tokyo"},
                                },
                            }
                        ],
                    },
                    "done": True,
                    "done_reason": "stop",
                }

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0),
            backend_selector=None,
            router_state=_router_state(),
            model="local-a",
            messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
            extra={
                "timeout": 180.0,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the weather in a location",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                    }
                ],
            },
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=6,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: None,
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 200
        assert body["done_reason"] == "tool_calls"
        assert calls == [
            (
                "local-a",
                30.0,
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the weather in a location",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                    }
                ],
            )
        ]

    def test_native_tool_loop_messages_are_normalized_for_ollama(self):
        transport = LiteLLMTransport(router=None, config=_config())

        messages = transport._native_chat_messages(
            [
                {"role": "user", "content": "Read the docs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_exec_1",
                            "type": "function",
                            "function": {
                                "name": "exec_command",
                                "arguments": '{"cmd":"ls -la","max_output_tokens":500}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": '{"stdout":"README.md\\n","exit_code":0}',
                    "tool_call_id": "call_exec_1",
                },
            ]
        )

        assert messages == [
            {"role": "user", "content": "Read the docs"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_exec_1",
                        "function": {
                            "name": "exec_command",
                            "arguments": {"cmd": "ls -la", "max_output_tokens": 500},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": '{"stdout":"README.md\\n","exit_code":0}',
                "tool_call_id": "call_exec_1",
            },
        ]

    def test_native_tool_loop_messages_accept_python_literal_argument_strings(self):
        transport = LiteLLMTransport(router=None, config=_config())

        messages = transport._native_chat_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_exec_1",
                            "type": "function",
                            "function": {
                                "name": "exec_command",
                                "arguments": "{'cmd': 'ls -la', 'max_output_tokens': 500}",
                            },
                        }
                    ],
                },
            ]
        )

        assert messages == [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_exec_1",
                        "function": {
                            "name": "exec_command",
                            "arguments": {"cmd": "ls -la", "max_output_tokens": 500},
                        },
                    }
                ],
            }
        ]

    @pytest.mark.asyncio
    async def test_invalid_request_error_does_not_loop_between_local_backends(self):
        calls = []
        diag_events = []

        class FakeTransport:
            async def native_chat(self, model, messages, *, extra=None, timeout=180.0):
                calls.append(model)
                raise RuntimeError("native Ollama HTTP 400: {\"error\":\"Value looks like object, but can't find closing '}' symbol\"}")

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class Selector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                raise AssertionError("invalid requests should not retry another backend")

        resp = await _handle_nonstream(
            transport=FakeTransport(),
            config=_config(),
            health_store=BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0),
            backend_selector=Selector(),
            router_state=_router_state(),
            model="local-a",
            messages=[
                {"role": "user", "content": "Read the docs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_exec_1",
                            "type": "function",
                            "function": {
                                "name": "exec_command",
                                "arguments": '{"cmd":"ls -la"}',
                            },
                        }
                    ],
                },
            ],
            extra={
                "timeout": 180.0,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "exec_command",
                            "description": "Run a command",
                            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                        },
                    }
                ],
            },
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=10,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            session_id="s1",
            request_id="r1",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
        )

        body = json.loads(resp.body.decode("utf-8"))
        assert resp.status_code == 500
        assert calls == ["local-a"]
        assert "can't find closing '}' symbol" in body["error"]
        assert not any(event == "backend_retry" for event, _ in diag_events)


class TestHandleStream:
    def test_streaming_tools_use_native_ollama_chat_stream_when_enabled(self):
        router_state = _router_state()

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                raise AssertionError("tool streams should bypass LiteLLM completion_stream")

            def native_chat_stream(self, model, messages, *, extra=None, timeout=180.0):
                yield {"message": {"thinking": "pondering"}, "done": False}
                yield {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_weather_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"location": "Tokyo"},
                                },
                            }
                        ]
                    },
                    "done": False,
                }
                yield {"message": {"content": ""}, "done": True}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=None,
                backend_selector=None,
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "What is the weather in Tokyo?"}],
                extra={
                    "timeout": 5.0,
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get the weather in a location",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"location": {"type": "string"}},
                                    "required": ["location"],
                                },
                            },
                        }
                    ],
                },
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=10,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert lines[0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert lines[-1]["done"] is True
        assert lines[-1]["done_reason"] == "tool_calls"

    def test_native_ollama_stream_chunks_emit_text(self):
        router_state = _router_state()

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                yield {"message": {"content": "hello"}, "done": False}
                yield {"message": {"content": " world"}, "done": False}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=None,
                backend_selector=None,
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 5.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert [line["message"]["content"] for line in lines[:-1]] == ["hello", " world"]
        assert lines[-1]["done"] is True

    def test_choice_message_stream_chunks_emit_text(self):
        router_state = _router_state()

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                yield {"choices": [{"message": {"content": "hello"}}]}
                yield {"choices": [{"message": {"content": " world"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=None,
                backend_selector=None,
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 5.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert [line["message"]["content"] for line in lines[:-1]] == ["hello", " world"]
        assert lines[-1]["done"] is True

    def test_multipart_message_content_stream_chunks_emit_text(self):
        router_state = _router_state()

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                yield {"message": {"content": [{"type": "output_text", "text": "hello"}]}, "done": False}
                yield {"message": {"content": [{"type": "output_text", "text": " world"}]}, "done": False}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=None,
                backend_selector=None,
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 5.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert [line["message"]["content"] for line in lines[:-1]] == ["hello", " world"]
        assert lines[-1]["done"] is True

    def test_timeout_emits_error_payload_and_cleans_up(self):
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                yield {"choices": [{"delta": {"content": "partial"}}]}
                raise TimeoutError("stream timeout")

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class NoRetrySelector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                return model_name, "stay_put"

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=health_store,
                backend_selector=NoRetrySelector(),
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 5.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert [line["done"] for line in lines] == [False, True]
        assert lines[0]["message"]["content"] == "partial"
        assert lines[-1]["done_reason"] == "error"
        assert "stream timeout" in lines[-1]["error"]
        assert router_state.active_models.active_count("local-a") == 0
        assert health_store.snapshot("local-a", stream=True)["fail_count"] == 0

    def test_stream_close_releases_active_model(self):
        router_state = _router_state()

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                yield {"choices": [{"delta": {"content": "first"}}]}
                yield {"choices": [{"delta": {"content": "second"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        gen = _iter_ndjson_stream(
            transport=FakeTransport(),
            config=_config(),
            health_store=None,
            backend_selector=None,
            router_state=router_state,
            model="local-a",
            messages=[{"role": "user", "content": "hi"}],
            extra={"timeout": 5.0},
            local_models=["local-a", "local-b"],
            cloud_model="cloud",
            prompt_tokens=3,
            thinking_tokens=0,
            t_request_start=0.0,
            created_at="2026-04-26T00:00:00Z",
            include_perf=False,
            ctx_debug={},
            context_limit=64000,
            _diag=lambda event, **kwargs: None,
        )

        first_obj = json.loads(next(gen))
        assert first_obj["message"]["content"] == "first"
        assert router_state.active_models.active_count("local-a") == 1

        gen.close()

        assert router_state.active_models.active_count("local-a") == 0

    def test_stream_timeout_falls_back_directly_to_cloud(self):
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                if model == "local-a":
                    raise TimeoutError("stream timeout")
                yield {"choices": [{"delta": {"content": "cloud"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class SelectorShouldNotRun:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                raise AssertionError("timeout fallback should bypass local retry selector")

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=health_store,
                backend_selector=SelectorShouldNotRun(),
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 180.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: None,
            )
        ]

        assert lines[0]["model"] == "cloud"
        assert lines[0]["message"]["content"] == "cloud"
        assert lines[-1]["done"] is True
        assert health_store.snapshot("local-a", stream=True)["fail_count"] == 0

    def test_stream_cloud_failure_requeues_to_local(self):
        router_state = _router_state()
        router_state.active_models._models.update({
            "local-a": {"active": 2, "last_used": 200.0},
            "local-b": {"active": 0, "last_used": 100.0},
        })
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        seen_calls = []
        diag_events = []

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                seen_calls.append((model, extra.get("timeout")))
                if model == "local-a":
                    raise TimeoutError("stream timeout")
                if model == "cloud":
                    raise RuntimeError("cloud service unavailable")
                yield {"choices": [{"delta": {"content": "requeued"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class Selector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                return "cloud", "local_wait_budget_exceeded"

            def choose_local(self, *, stream, local_models, cloud_model):
                return "local-b", {"reason": "least_active_healthy", "selected_active": 0}

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=health_store,
                backend_selector=Selector(),
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 180.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
            )
        ]

        assert seen_calls == [("local-a", 30.0), ("cloud", 180.0), ("local-b", 300.0)]
        assert lines[0]["model"] == "local-b"
        assert lines[0]["message"]["content"] == "requeued"
        assert lines[-1]["done"] is True
        assert any(event == "local_requeue" for event, _ in diag_events)

    def test_empty_local_stream_retries_to_cloud(self):
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        diag_events = []

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                if model == "local-a":
                    yield {"message": {"thinking": "pondering"}, "done": False}
                    yield {"message": {"thinking": "still pondering"}, "done": False}
                    yield {"done": True}
                    return
                yield {"choices": [{"delta": {"content": "cloud answer"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class Selector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                return "cloud", "empty_local_stream"

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=health_store,
                backend_selector=Selector(),
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 180.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
            )
        ]

        assert lines[0]["model"] == "cloud"
        assert lines[0]["message"]["content"] == "cloud answer"
        assert lines[-1]["done"] is True
        assert any(event == "empty_stream_completion" for event, _ in diag_events)
        retries = [payload for event, payload in diag_events if event == "backend_retry"]
        assert len(retries) == 1
        assert retries[0]["retry_model"] == "cloud"

    def test_empty_local_stream_does_not_loop_across_local_backends(self):
        router_state = _router_state()
        health_store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        diag_events = []
        seen_calls = []

        class FakeTransport:
            def completion_stream(self, model, messages, *, extra=None):
                seen_calls.append(model)
                if model in {"local-a", "local-b"}:
                    yield {"choices": [{"delta": {"reasoning_content": "thinking..."}}]}
                    yield {"choices": [{"delta": {"reasoning_content": "still thinking..."}}]}
                    yield {"done": True}
                    return
                yield {"choices": [{"delta": {"content": "cloud answer"}}]}

            def model_num_ctx(self, model_name: str) -> int:
                return 64000

        class Selector:
            def fallback_after_failure(self, model_name, *, stream, local_models, cloud_model):
                if model_name == "local-a":
                    return "local-b", "retry_other_local_backend"
                if model_name == "local-b":
                    return "local-a", "retry_other_local_backend"
                return cloud_model, "cloud_no_retry"

        lines = [
            json.loads(line)
            for line in _iter_ndjson_stream(
                transport=FakeTransport(),
                config=_config(),
                health_store=health_store,
                backend_selector=Selector(),
                router_state=router_state,
                model="local-a",
                messages=[{"role": "user", "content": "hi"}],
                extra={"timeout": 180.0},
                local_models=["local-a", "local-b"],
                cloud_model="cloud",
                prompt_tokens=3,
                thinking_tokens=0,
                t_request_start=0.0,
                created_at="2026-04-26T00:00:00Z",
                include_perf=False,
                ctx_debug={},
                context_limit=64000,
                _diag=lambda event, **kwargs: diag_events.append((event, kwargs)),
            )
        ]

        assert seen_calls == ["local-a", "local-b", "cloud"]
        assert lines[0]["model"] == "cloud"
        assert lines[0]["message"]["content"] == "cloud answer"
        retries = [payload for event, payload in diag_events if event == "backend_retry"]
        assert [payload["retry_model"] for payload in retries] == ["local-b", "cloud"]
        assert retries[-1]["reason"] == "empty_stream_local_exhausted"
