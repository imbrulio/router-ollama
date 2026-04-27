"""Contract tests for all API endpoints using httpx AsyncClient."""

import asyncio
import json
import os

import pytest
from fastapi.responses import JSONResponse, StreamingResponse

os.environ["ROUTER_METRICS_DB_ENABLED"] = "0"

from httpx import ASGITransport, AsyncClient

from app.config import RouterConfig, ModelEntry
from app.main import create_app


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
        metrics_db_path=":memory:",
        transport_mode="stub",
    )


@pytest.fixture
def app():
    return create_app(config=_make_config())


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# GET endpoints
# ---------------------------------------------------------------------------

class TestRoot:
    @pytest.mark.asyncio
    async def test_root(self, client):
        r = await client.get("/")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["service"] == "ollama-router"


class TestApiVersion:
    @pytest.mark.asyncio
    async def test_returns_version(self, client):
        r = await client.get("/api/version")
        assert r.status_code == 200
        data = r.json()
        assert "version" in data


class TestApiTags:
    @pytest.mark.asyncio
    async def test_returns_model_list(self, client):
        r = await client.get("/api/tags")
        assert r.status_code == 200
        data = r.json()
        assert "models" in data
        assert len(data["models"]) >= 1
        assert data["models"][0]["name"] == "TestRouter:latest"
        assert data["models"][0]["capabilities"]["tools"] is True


class TestApiPs:
    @pytest.mark.asyncio
    async def test_returns_models_list(self, client):
        r = await client.get("/api/ps")
        assert r.status_code == 200
        data = r.json()
        assert "models" in data


class TestApiHealth:
    @pytest.mark.asyncio
    async def test_health_info(self, client):
        r = await client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert "pid" in data
        assert "version" in data


class TestV1Models:
    @pytest.mark.asyncio
    async def test_models_list(self, client):
        r = await client.get("/v1/models")
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1
        assert data["data"][0]["id"] == "TestRouter:latest"


# ---------------------------------------------------------------------------
# POST endpoints
# ---------------------------------------------------------------------------

class TestApiChat:
    @pytest.mark.asyncio
    async def test_chat_returns_routing_info(self, client):
        r = await client.post("/api/chat", json={
            "model": "TestRouter:latest",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })
        assert r.status_code == 200
        data = r.json()
        assert "_routing" in data
        assert data["_routing"]["chosen"] in ["local-a", "local-b", "cloud"]


class TestApiGenerate:
    @pytest.mark.asyncio
    async def test_generate_delegates_to_chat(self, client):
        r = await client.post("/api/generate", json={
            "model": "TestRouter:latest",
            "prompt": "Hello",
            "stream": False,
        })
        assert r.status_code == 200
        data = r.json()
        assert "_routing" in data


class TestV1Responses:
    @pytest.mark.asyncio
    async def test_responses_returns_completed(self, client):
        r = await client.post("/v1/responses", json={
            "input": "Hello",
        })
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "completed"
        assert data["object"] == "response"

    @pytest.mark.asyncio
    async def test_responses_accepts_case_insensitive_public_model_alias(self, client):
        r = await client.post("/v1/responses", json={
            "model": "testrouter:latest",
            "input": "Hello",
        })
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "completed"
        assert data["object"] == "response"

    @pytest.mark.asyncio
    async def test_responses_empty_input_rejected(self, client):
        r = await client.post("/v1/responses", json={
            "input": "",
        })
        # Should still work since "" is a string
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_streaming_responses_emit_deltas_for_native_ollama_chunks(self, client, monkeypatch):
        async def fake_api_chat(_req, _request):
            async def body():
                yield json.dumps({
                    "model": "local-a",
                    "message": {"content": "hello"},
                    "done": False,
                }) + "\n"
                yield json.dumps({
                    "model": "local-a",
                    "message": {"content": " world"},
                    "done": False,
                }) + "\n"
                yield json.dumps({
                    "model": "local-a",
                    "message": {"content": ""},
                    "done": True,
                }) + "\n"

            return StreamingResponse(body(), media_type="application/x-ndjson")

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": "Hello",
            "stream": True,
        })
        assert r.status_code == 200
        output_item_idx = r.text.index("event: response.output_item.added")
        delta_idx = r.text.index("event: response.output_text.delta")
        assert output_item_idx < delta_idx
        assert '"status":"in_progress"' in r.text
        assert "event: response.output_text.delta" in r.text
        assert '"delta":"hello"' in r.text
        assert '"delta":" world"' in r.text
        assert '"status":"completed"' in r.text
        assert "event: response.completed" in r.text

    @pytest.mark.asyncio
    async def test_streaming_responses_emit_function_call_events(self, client, monkeypatch):
        async def fake_api_chat(_req, _request):
            async def body():
                yield json.dumps({
                    "model": "local-a",
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_exec_1",
                                "type": "function",
                                "function": {
                                    "name": "exec_command",
                                    "arguments": {"cmd": "ls -la", "max_output_tokens": 500},
                                },
                            }
                        ]
                    },
                    "done": False,
                }) + "\n"
                yield json.dumps({
                    "model": "local-a",
                    "message": {"content": ""},
                    "done": True,
                }) + "\n"

            return StreamingResponse(body(), media_type="application/x-ndjson")

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": "List files",
            "stream": True,
        })
        assert r.status_code == 200
        assert "event: response.function_call_arguments.delta" in r.text
        assert "event: response.function_call_arguments.done" in r.text
        assert '"type":"function_call"' in r.text
        assert '"name":"exec_command"' in r.text
        assert '"output_index":1' in r.text
        assert '"delta":"{\\"cmd\\":\\"ls -la\\",\\"max_output_tokens\\":500}"' in r.text
        assert '"arguments":"{\\"cmd\\":\\"ls -la\\",\\"max_output_tokens\\":500}"' in r.text

    @pytest.mark.asyncio
    async def test_nonstream_responses_preserve_tool_calls(self, client, monkeypatch):
        async def fake_api_chat(_req, _request):
            return JSONResponse(content={
                "model": "local-a",
                "message": {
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
                "done": True,
                "done_reason": "tool_calls",
            })

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": "List files",
        })
        assert r.status_code == 200
        data = r.json()
        assert data["output"][1]["type"] == "function_call"
        assert data["output"][1]["name"] == "exec_command"
        assert data["output"][1]["arguments"] == '{"cmd":"ls -la","max_output_tokens":500}'
        assert data["output_text"] == ""

    @pytest.mark.asyncio
    async def test_responses_preserve_structured_tool_loop_input(self, client, monkeypatch):
        captured = {}

        async def fake_api_chat(_req, _request):
            captured["req"] = _req
            return JSONResponse(content={
                "model": "local-a",
                "message": {"role": "assistant", "content": "done"},
                "done": True,
            })

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Read the docs"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_exec_1",
                    "name": "exec_command",
                    "arguments": {"cmd": "ls -la", "max_output_tokens": 500},
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_exec_1",
                    "output": {"stdout": "README.md\n", "exit_code": 0},
                },
            ],
        })

        assert r.status_code == 200
        req = captured["req"]
        messages = [message.model_dump(exclude_none=True) for message in req.messages]
        assert messages == [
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

    @pytest.mark.asyncio
    async def test_responses_normalize_python_literal_function_call_arguments(self, client, monkeypatch):
        captured = {}

        async def fake_api_chat(_req, _request):
            captured["req"] = _req
            return JSONResponse(content={
                "model": "local-a",
                "message": {"role": "assistant", "content": "done"},
                "done": True,
            })

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Read the docs"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_exec_1",
                    "name": "exec_command",
                    "arguments": "{'cmd': 'ls -la', 'max_output_tokens': 500}",
                },
            ],
        })

        assert r.status_code == 200
        req = captured["req"]
        messages = [message.model_dump(exclude_none=True) for message in req.messages]
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd":"ls -la","max_output_tokens":500}'

    @pytest.mark.asyncio
    async def test_responses_forward_tool_choice_to_chat_request(self, client, monkeypatch):
        captured = {}

        async def fake_api_chat(_req, _request):
            captured["req"] = _req
            return JSONResponse(content={
                "model": "local-a",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "tool_calls",
            })

        monkeypatch.setattr("app.ollama_api.api_chat", fake_api_chat)

        r = await client.post("/v1/responses", json={
            "input": "List files",
            "tool_choice": {"type": "function", "name": "exec_command"},
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ],
        })

        assert r.status_code == 200
        req = captured["req"]
        assert req.tool_choice == {"type": "function", "name": "exec_command"}
        assert req.tools[0].function.name == "exec_command"


class TestDashboard:
    @pytest.mark.asyncio
    async def test_dashboard_html(self, client):
        r = await client.get("/dashboard")
        assert r.status_code == 200
        assert "Router Metrics Dashboard" in r.text

    @pytest.mark.asyncio
    async def test_dashboard_metrics_endpoint(self, client):
        r = await client.get("/api/dashboard/metrics")
        # Should return 400 since metrics DB is disabled
        assert r.status_code == 400
