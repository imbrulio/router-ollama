"""Tests for app.schemas."""

from app.schemas import (
    OllamaMessage,
    OllamaChatRequest,
    OllamaGenerateRequest,
    OpenAIResponsesRequest,
    OpenAIResponsesTool,
    RouteDecision,
)


class TestOllamaMessage:
    def test_basic_message(self):
        msg = OllamaMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_message_with_tool_calls(self):
        from app.schemas import ToolCall, ToolCallFunction
        tc = ToolCall(id="call_1", type="function", function=ToolCallFunction(name="get_weather", arguments='{"city":"SF"}'))
        msg = OllamaMessage(role="assistant", content="", tool_calls=[tc])
        assert msg.tool_calls[0].function.name == "get_weather"


class TestOllamaChatRequest:
    def test_basic_request(self):
        req = OllamaChatRequest(
            model="test-model",
            messages=[OllamaMessage(role="user", content="Hello")],
        )
        assert req.model == "test-model"
        assert req.stream is True  # default

    def test_request_with_options(self):
        req = OllamaChatRequest(
            model="test",
            messages=[OllamaMessage(role="user", content="Hi")],
            options={"num_ctx": 32000},
        )
        assert req.options == {"num_ctx": 32000}


class TestOllamaGenerateRequest:
    def test_basic_request(self):
        req = OllamaGenerateRequest(model="test", prompt="Hello")
        assert req.model == "test"
        assert req.prompt == "Hello"


class TestOpenAIResponsesRequest:
    def test_basic_request(self):
        req = OpenAIResponsesRequest(input="Hello")
        assert req.input == "Hello"

    def test_request_with_metadata(self):
        req = OpenAIResponsesRequest(input="Hello", metadata={"user": "test"})
        assert req.metadata == {"user": "test"}


class TestOpenAIResponsesTool:
    def test_normalize_function_format(self):
        tool = OpenAIResponsesTool(
            type="function",
            function={"name": "test", "description": "A test", "parameters": {}},
        )
        assert tool.function is not None

    def test_normalize_name_format(self):
        tool = OpenAIResponsesTool(type="function", name="test", description="A test")
        # The model_validator should convert name+description to function
        assert tool.function is not None
        assert tool.function.name == "test"


class TestRouteDecision:
    def test_basic_decision(self):
        decision = RouteDecision(chosen_model="local-a")
        assert decision.chosen_model == "local-a"
        assert decision.classifier_output == {}
