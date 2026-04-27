"""Pydantic models for request/response schemas.

These models define the wire format for both Ollama-native and
OpenAI-compatible endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Ollama-native schemas
# ---------------------------------------------------------------------------


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: ToolCallFunction


class OllamaMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class OllamaToolFunctionParameter(BaseModel):
    type: str = "object"
    properties: Optional[Dict[str, Any]] = None
    required: Optional[List[str]] = None


class OllamaToolFunction(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[OllamaToolFunctionParameter] = None


class OllamaTool(BaseModel):
    type: str = "function"
    function: OllamaToolFunction


class OllamaChatRequest(BaseModel):
    model: str
    messages: List[OllamaMessage]
    stream: Optional[bool] = True
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[str] = Field(default=None, alias="keep_alive")
    tools: Optional[List[OllamaTool]] = None
    tool_choice: Optional[Any] = None


class OllamaGenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = True
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[str] = Field(default=None, alias="keep_alive")


# ---------------------------------------------------------------------------
# OpenAI Responses API schemas
# ---------------------------------------------------------------------------


class OpenAIResponsesToolFunction(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class OpenAIResponsesTool(BaseModel):
    type: str = "function"
    function: Optional[OpenAIResponsesToolFunction] = None
    name: Optional[str] = None
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    strict: Optional[bool] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_function(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v
        if v.get("function") is not None:
            return v
        if v.get("name") is not None:
            v = dict(v)
            v["function"] = {
                "name": v.pop("name"),
                "description": v.pop("description", None),
                "parameters": v.pop("parameters", None),
            }
            v.pop("strict", None)
        return v


class OpenAIResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    input: Any
    stream: Optional[bool] = False
    instructions: Optional[str] = None
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    tools: Optional[List[OpenAIResponsesTool]] = None
    tool_choice: Optional[Any] = None
    previous_response_id: Optional[str] = None
    parallel_tool_calls: Optional[bool] = None
    reasoning: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Internal routing decision
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """Captures the full routing decision for a request."""
    chosen_model: str
    classifier_output: Dict[str, Any] = Field(default_factory=dict)
    context_escalation: Dict[str, Any] = Field(default_factory=dict)
    thinking_tokens: int = 0
    reason: str = ""
    prompt_tokens: int = 0


__all__ = [
    "ToolCallFunction",
    "ToolCall",
    "OllamaMessage",
    "OllamaToolFunctionParameter",
    "OllamaToolFunction",
    "OllamaTool",
    "OllamaChatRequest",
    "OllamaGenerateRequest",
    "OpenAIResponsesToolFunction",
    "OpenAIResponsesTool",
    "OpenAIResponsesRequest",
    "RouteDecision",
]
