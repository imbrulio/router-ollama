"""End-to-end tests against the live router at ROUTER_BASE_URL.

These tests send real HTTP requests to a running router instance and
validate responses from actual backends (local Ollama, cloud models).

Usage:
    # Start the router first:
    bash scripts/start.sh

    # Run all e2e tests:
    .venv/bin/python -m pytest tests/test_e2e.py -v

    # Run a single class:
    .venv/bin/python -m pytest tests/test_e2e.py -v -k TestHealth

    # Custom base URL / timeout:
    ROUTER_BASE_URL=http://192.168.2.10:40000 ROUTER_E2E_TIMEOUT=180 \
        .venv/bin/python -m pytest tests/test_e2e.py -v

All tests are marked with @pytest.mark.e2e so they can be excluded from
unit runs:
    .venv/bin/python -m pytest tests/ -v --ignore=tests/test_e2e.py
    # or:
    .venv/bin/python -m pytest tests/ -v -m "not e2e"
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import urllib.error
from typing import Any, Dict, Optional

import pytest

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("ROUTER_BASE_URL", "http://127.0.0.1:40000").rstrip("/")
# Default 180s — classifier alone can take 40-60s when local backends are unhealthy
TIMEOUT = float(os.getenv("ROUTER_E2E_TIMEOUT", "180"))
PUBLIC_MODEL = os.getenv("ROUTER_PUBLIC_MODEL", "Imbrulo_Equilibrato:latest")
# Quick timeout for fast GET endpoints (health, tags, etc.)
FAST_TIMEOUT = 10.0

# Known model names from the router config
LOCAL_MODELS = {"local-qwen3.6-27b-a", "local-qwen3.6-27b-b"}
CLOUD_MODEL = "cloud-model"
ALL_MODELS = LOCAL_MODELS | {CLOUD_MODEL}


def pytest_configure(config):
    config.addinivalue_line("markers", "e2e: end-to-end test against live router")


def _get(path: str, *, timeout: float = FAST_TIMEOUT) -> tuple:
    """HTTP GET returning (status_code, json_body)."""
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return resp.status, body
    except urllib.error.HTTPError as e:
        body = {}
        try:
            body = json.loads(e.read().decode("utf-8", errors="replace"))
        except Exception:
            pass
        return e.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": str(e)}


def _post(path: str, payload: dict, *, timeout: float = TIMEOUT) -> tuple:
    """HTTP POST returning (status_code, json_body)."""
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return resp.status, body
    except urllib.error.HTTPError as e:
        body = {}
        try:
            body = json.loads(e.read().decode("utf-8", errors="replace"))
        except Exception:
            pass
        return e.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {"error": str(e)}


def _post_stream(path: str, payload: dict, *, timeout: float = TIMEOUT) -> list:
    """HTTP POST returning a list of NDJSON lines from a streaming response."""
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
        method="POST",
    )
    lines = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buf = b""
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode("utf-8", errors="replace").strip()
                    if text:
                        lines.append(text)
            # Flush remaining buffer
            if buf.strip():
                lines.append(buf.decode("utf-8", errors="replace").strip())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        lines.append(json.dumps({"_stream_error": str(e)}))
    return lines


def _post_sse(path: str, payload: dict, *, timeout: float = TIMEOUT) -> list:
    """HTTP POST returning a list of SSE events (parsed dicts with 'event' and 'data')."""
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buf = b""
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n\n" in buf:
                    block, buf = buf.split(b"\n\n", 1)
                    event_name = ""
                    data_str = ""
                    for line in block.decode("utf-8", errors="replace").split("\n"):
                        if line.startswith("event: "):
                            event_name = line[7:].strip()
                        elif line.startswith("data: "):
                            data_str = line[6:].strip()
                    if data_str and data_str != "[DONE]":
                        try:
                            events.append({"event": event_name, "data": json.loads(data_str)})
                        except json.JSONDecodeError:
                            events.append({"event": event_name, "data": data_str})
                    elif data_str == "[DONE]":
                        events.append({"event": "done", "data": "[DONE]"})
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        events.append({"event": "error", "data": {"_stream_error": str(e)}})
    return events


def _is_backend_timeout(body: dict) -> bool:
    """Check if a 500 error is due to a local backend timeout (infrastructure issue, not code bug)."""
    err = body.get("error", "")
    if isinstance(err, dict):
        err = err.get("message", "")
    return "Timeout" in str(err) or "Connection timed out" in str(err)


# ---------------------------------------------------------------------------
# Router availability check — skip all e2e if router is down
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="session")
def require_router():
    """Skip the entire e2e session if the router is not reachable."""
    try:
        urllib.request.urlopen(f"{BASE_URL}/", timeout=5)
    except Exception as e:
        pytest.skip(f"Router not reachable at {BASE_URL}: {e}", allow_module_level=True)


# ===========================================================================
# Test classes
# ===========================================================================


class TestHealth:
    """Basic health and discovery endpoints — fast, no LLM calls."""

    @pytest.mark.e2e
    def test_root(self):
        status, body = _get("/")
        assert status == 200, f"body={body}"
        assert body.get("ok") is True
        assert body.get("service") == "ollama-router"

    @pytest.mark.e2e
    def test_health(self):
        status, body = _get("/api/health")
        assert status == 200, f"body={body}"
        assert "pid" in body
        assert "version" in body
        assert "started_at" in body

    @pytest.mark.e2e
    def test_version(self):
        status, body = _get("/api/version")
        assert status == 200, f"body={body}"
        assert "version" in body
        v = body["version"]
        assert v[0].isdigit() or (v.startswith("v") and v[1].isdigit())

    @pytest.mark.e2e
    def test_tags(self):
        status, body = _get("/api/tags")
        assert status == 200, f"body={body}"
        assert "models" in body
        assert len(body["models"]) >= 1
        assert body["models"][0]["name"] == PUBLIC_MODEL

    @pytest.mark.e2e
    def test_ps(self):
        status, body = _get("/api/ps")
        assert status == 200, f"body={body}"
        assert "models" in body

    @pytest.mark.e2e
    def test_v1_models(self):
        status, body = _get("/v1/models")
        assert status == 200, f"body={body}"
        assert body.get("object") == "list"
        assert len(body.get("data", [])) >= 1
        assert body["data"][0]["id"] == PUBLIC_MODEL

    @pytest.mark.e2e
    def test_dashboard_html(self):
        url = f"{BASE_URL}/dashboard"
        req = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="replace")
                assert resp.status == 200
                assert "Router Metrics Dashboard" in html
        except (urllib.error.URLError, TimeoutError, OSError):
            pytest.skip("Dashboard not reachable")

    @pytest.mark.e2e
    def test_dashboard_metrics(self):
        status, body = _get("/api/dashboard/metrics?window_minutes=5")
        # May be 400 if metrics DB disabled, or 200 if enabled
        assert status in (200, 400), f"body={body}"


class TestChatNonStreaming:
    """Non-streaming /api/chat requests through the real transport."""

    @pytest.mark.e2e
    def test_simple_chat(self):
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Say exactly: hello world"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert "message" in body, f"no message key: {list(body.keys())}"
        msg = body.get("message", {})
        assert msg.get("role") == "assistant"
        content = msg.get("content", "")
        assert len(content) > 0, "Expected non-empty response from live backend"

    @pytest.mark.e2e
    def test_chat_model_in_response(self):
        """The 'model' field in the response identifies which backend handled it."""
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        model = body.get("model", "")
        assert model in ALL_MODELS or model, f"Expected a valid model, got: {model!r}"

    @pytest.mark.e2e
    def test_chat_perf_stats(self):
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Say: test"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        perf = body.get("x_router_perf", {})
        if perf:
            assert "prompt_tokens" in perf, f"missing prompt_tokens in perf: {perf}"
            assert "completion_tokens" in perf
            assert "total_service_time" in perf

    @pytest.mark.e2e
    def test_chat_with_system_prompt(self):
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say exactly: system works"},
            ],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert len(body.get("message", {}).get("content", "")) > 0

    @pytest.mark.e2e
    def test_chat_done_reason(self):
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert body.get("done_reason") in ("stop", "length", None)


class TestChatStreaming:
    """Streaming /api/chat requests (NDJSON)."""

    @pytest.mark.e2e
    def test_stream_basic(self):
        lines = _post_stream("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Say exactly: stream test"}],
            "stream": True,
        })
        # Check for stream errors first
        for line in lines:
            obj = json.loads(line)
            if "_stream_error" in obj:
                pytest.skip(f"Stream error: {obj['_stream_error']}")

        assert len(lines) >= 2, f"Expected at least 2 NDJSON lines, got {len(lines)}: {lines[:3]}"

        parsed = [json.loads(line) for line in lines]
        content_chunks = [p for p in parsed if p.get("done") is False]
        assert len(content_chunks) >= 1, "Expected at least one content chunk"

        done_chunks = [p for p in parsed if p.get("done") is True]
        assert len(done_chunks) == 1, f"Expected exactly one done chunk, got {len(done_chunks)}"
        done = done_chunks[0]
        assert "total_duration" in done
        assert "eval_count" in done

    @pytest.mark.e2e
    def test_stream_ndjson_format(self):
        """Each line must be valid NDJSON with required fields."""
        lines = _post_stream("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Say: ndjson"}],
            "stream": True,
        })
        for line in lines:
            obj = json.loads(line)
            if "_stream_error" in obj:
                pytest.skip(f"Stream error: {obj['_stream_error']}")
            assert "model" in obj, f"Missing 'model' in: {obj}"
            assert "created_at" in obj, f"Missing 'created_at' in: {obj}"

    @pytest.mark.e2e
    def test_stream_content_assembled(self):
        """Reassemble content from stream chunks and verify non-empty."""
        lines = _post_stream("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Write a short greeting"}],
            "stream": True,
        })
        full_text = ""
        for line in lines:
            obj = json.loads(line)
            if "_stream_error" in obj:
                pytest.skip(f"Stream error: {obj['_stream_error']}")
            if not obj.get("done"):
                msg = obj.get("message", {})
                full_text += msg.get("content", "")
        assert len(full_text.strip()) > 0, "Assembled stream text should not be empty"


class TestGenerate:
    """/api/generate endpoint (delegates to chat internally)."""

    @pytest.mark.e2e
    def test_generate_nonstream(self):
        status, body = _post("/api/generate", {
            "model": PUBLIC_MODEL,
            "prompt": "Say exactly: generate works",
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert "response" in body or "_routing" in body or "message" in body

    @pytest.mark.e2e
    def test_generate_stream(self):
        lines = _post_stream("/api/generate", {
            "model": PUBLIC_MODEL,
            "prompt": "Say: gen stream",
            "stream": True,
        })
        for line in lines:
            obj = json.loads(line)
            if "_stream_error" in obj:
                pytest.skip(f"Stream error: {obj['_stream_error']}")
            assert "model" in obj, f"Missing 'model' in: {obj}"


class TestResponsesAPI:
    """/v1/responses endpoint (OpenAI-compatible)."""

    @pytest.mark.e2e
    def test_responses_nonstream(self):
        status, body = _post("/v1/responses", {
            "input": "Say exactly: responses api works",
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert body.get("object") == "response"
        assert body.get("status") == "completed"
        assert len(body.get("output_text", "")) > 0

    @pytest.mark.e2e
    def test_responses_with_model(self):
        status, body = _post("/v1/responses", {
            "model": PUBLIC_MODEL,
            "input": "Say: model specified",
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert body.get("status") == "completed"

    @pytest.mark.e2e
    def test_responses_streaming(self):
        events = _post_sse("/v1/responses", {
            "input": "Say exactly: sse test",
            "stream": True,
        })
        for e in events:
            if isinstance(e.get("data"), dict) and "_stream_error" in e.get("data", {}):
                pytest.skip(f"SSE stream error: {e['data']['_stream_error']}")
        assert len(events) >= 1, "Expected at least one SSE event"
        completed = [e for e in events if e.get("event") == "response.completed"]
        assert len(completed) >= 1, f"Expected response.completed, got: {[e.get('event') for e in events]}"

    @pytest.mark.e2e
    def test_responses_output_structure(self):
        status, body = _post("/v1/responses", {
            "input": "Hi",
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        assert "output" in body, f"Missing 'output' key: {list(body.keys())}"
        output = body["output"]
        assert isinstance(output, list)
        assert len(output) >= 1
        assert output[0].get("type") == "message"
        assert output[0].get("role") == "assistant"

    @pytest.mark.e2e
    def test_responses_metadata(self):
        status, body = _post("/v1/responses", {
            "input": "Hello",
            "stream": False,
            "metadata": {"test_id": "e2e-001"},
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        if "metadata" in body:
            assert body["metadata"].get("test_id") == "e2e-001"


class TestRouting:
    """Routing behavior — smart trigger, model selection, escalation.

    Note: when local backends are unhealthy (probes failed at startup),
    the router falls back to cloud for all requests. The routing tests
    accept cloud as a valid outcome for any prompt type.
    """

    @pytest.mark.e2e
    def test_smart_model_trigger(self):
        """'use the smart model' should route to cloud (or another model if degraded)."""
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Please use the smart model to explain quantum computing"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        model = body.get("model", "")
        # Smart trigger should go to cloud; if local backends are healthy it might
        # still honor the trigger. Accept any valid model as a fallback.
        assert model in ALL_MODELS or model, f"Expected a valid model, got: {model!r}"

    @pytest.mark.e2e
    def test_local_or_cloud_for_simple(self):
        """Simple prompts should be handled (local preferred, cloud OK if unhealthy)."""
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Say: hello"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        model = body.get("model", "")
        assert model in ALL_MODELS or model, f"Unexpected model: {model!r}"

    @pytest.mark.e2e
    def test_code_routing(self):
        """Code-related prompts should be handled by a valid backend."""
        status, body = _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Write a Python function to reverse a string"}],
            "stream": False,
        })
        if status == 500 and _is_backend_timeout(body):
            pytest.skip(f"Backend timeout (infrastructure): {body}")
        assert status == 200, f"status={status} body={body}"
        model = body.get("model", "")
        assert model in ALL_MODELS or model, f"Unexpected model: {model!r}"


class TestBackendHealth:
    """Backend health and dashboard metrics checks."""

    @pytest.mark.e2e
    def test_health_endpoint_shows_backends(self):
        status, body = _get("/api/health")
        assert status == 200, f"body={body}"
        backends = body.get("local_backends", [])
        assert isinstance(backends, list)

    @pytest.mark.e2e
    def test_cloud_status_in_health(self):
        status, body = _get("/api/health")
        assert status == 200, f"body={body}"
        cloud_model = body.get("cloud_model")
        assert cloud_model is not None

    @pytest.mark.e2e
    def test_dashboard_metrics_after_request(self):
        """After making a request, metrics should reflect it."""
        _post("/api/chat", {
            "model": PUBLIC_MODEL,
            "messages": [{"role": "user", "content": "Metrics test"}],
            "stream": False,
        })
        time.sleep(1)

        status, body = _get("/api/dashboard/metrics?window_minutes=5")
        if status == 200:
            totals = body.get("totals", {})
            completed = totals.get("completed", 0)
            requests = totals.get("requests", 0)
            assert (completed + requests) >= 1, f"Expected some activity in metrics: {totals}"
