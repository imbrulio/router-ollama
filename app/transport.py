"""Transport layer — wraps all LiteLLM Router I/O.

This module owns the creation and use of the ``litellm.Router`` instance.
All blocking calls go through ``asyncio.to_thread()`` to avoid blocking
the async event loop.  The router is optional: if litellm is not importable
the app degrades gracefully to stub responses.
"""

from __future__ import annotations

import asyncio
import ast
import json
import logging
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ollama-router.transport")

# ---------------------------------------------------------------------------
# Lazy litellm import
# ---------------------------------------------------------------------------

_router_class = None


def _get_router_class():
    global _router_class
    if _router_class is None:
        try:
            from litellm import Router
            _router_class = Router
        except ImportError:
            logger.warning("litellm.Router not importable — transport stubs active")
            _router_class = False  # sentinel: tried and failed
    return _router_class if _router_class is not False else None


# ---------------------------------------------------------------------------
# Model list builder (from RouterConfig)
# ---------------------------------------------------------------------------

def build_model_list(config: Any) -> List[Dict[str, Any]]:
    """Build the litellm model_list from RouterConfig.models entries."""
    model_list: List[Dict[str, Any]] = []
    for m in config.models:
        entry: Dict[str, Any] = {
            "model_name": m.name,
            "expense_rank": m.expense_rank,
            "litellm_params": {
                "model": f"ollama/{m.tag}",
                "api_base": m.api_base,
                "extra_body": {"options": {"num_ctx": m.num_ctx}},
            },
        }
        model_list.append(entry)
    return model_list


# ---------------------------------------------------------------------------
# Router wrapper
# ---------------------------------------------------------------------------

@dataclass
class LiteLLMTransport:
    """Wraps a litellm.Router instance with async, retry-aware methods."""

    router: Any = None  # litellm.Router or None
    config: Any = None  # RouterConfig

    # -- Construction helpers ------------------------------------------------

    @classmethod
    def create(cls, config: Any) -> "LiteLLMTransport":
        """Create a transport, initialising the litellm.Router if available."""
        RouterClass = _get_router_class()
        router = None
        # transport_mode: 'auto' = use litellm if available, 'stub' = force stub mode
        if RouterClass is not None and getattr(config, 'transport_mode', 'auto') != 'stub':
            model_list = build_model_list(config)
            router = RouterClass(
                model_list=model_list,
                num_retries=config.litellm_num_retries,
                set_verbose=False,
                debug_level="INFO",
            )
            logger.info("litellm.Router initialised with %d models", len(model_list))
        else:
            logger.warning("litellm.Router unavailable — running in stub mode")
        return cls(router=router, config=config)

    @property
    def available(self) -> bool:
        return self.router is not None

    # -- Non-streaming completion --------------------------------------------

    async def completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: float = 180.0,
    ) -> Any:
        """Run a non-streaming completion via asyncio.to_thread().

        Returns the raw litellm response object.
        Raises on failure (caller handles retry).
        """
        if not self.available:
            raise RuntimeError("litellm.Router not available")
        call_extra = dict(extra or {})
        call_extra["timeout"] = timeout
        return await asyncio.wait_for(
            asyncio.to_thread(
                self.router.completion,
                model=model,
                messages=messages,
                **call_extra,
            ),
            timeout=timeout + 2.0,
        )

    # -- Streaming completion ------------------------------------------------

    def completion_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        extra: Optional[Dict[str, Any]] = None,
    ):
        """Return a synchronous iterator of streaming chunks.

        This is a *synchronous* call (designed to run inside asyncio.to_thread
        or as a generator fed by a thread).  The caller is responsible for
        wrapping in a thread if needed.
        """
        if not self.available:
            raise RuntimeError("litellm.Router not available")
        call_extra = dict(extra or {})
        return self.router.completion(
            model=model,
            messages=messages,
            stream=True,
            **call_extra,
        )

    # -- Model context lookup ------------------------------------------------

    def model_num_ctx(self, model_name: str) -> int:
        """Return the num_ctx for a model from config."""
        for m in self.config.models:
            if m.name == model_name:
                return m.num_ctx
        return self.config.default_model_ctx

    def _model_entry(self, model_name: str) -> Any:
        for m in self.config.models:
            if m.name == model_name:
                return m
        return None

    def _native_chat_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize chat history to the native Ollama wire shape.

        Prior assistant tool calls must use object-valued ``arguments`` and do
        not need the OpenAI-style top-level ``type`` field.
        """
        def _normalize_tool_arguments(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            text = value.strip()
            if not text:
                return value
            for parser in (json.loads, ast.literal_eval):
                try:
                    return parser(text)
                except Exception:
                    continue
            return value

        normalized: List[Dict[str, Any]] = []
        for raw_message in messages:
            if not isinstance(raw_message, dict):
                normalized.append(raw_message)
                continue

            message = dict(raw_message)
            raw_tool_calls = message.get("tool_calls")
            if isinstance(raw_tool_calls, list):
                tool_calls_out: List[Dict[str, Any]] = []
                for raw_tool_call in raw_tool_calls:
                    if not isinstance(raw_tool_call, dict):
                        continue
                    function = raw_tool_call.get("function")
                    if not isinstance(function, dict):
                        continue

                    arguments = _normalize_tool_arguments(function.get("arguments"))

                    tool_call_out: Dict[str, Any] = {
                        "function": {
                            "name": function.get("name", ""),
                            "arguments": arguments,
                        }
                    }
                    if raw_tool_call.get("id") is not None:
                        tool_call_out["id"] = raw_tool_call.get("id")
                    tool_calls_out.append(tool_call_out)

                if tool_calls_out:
                    message["tool_calls"] = tool_calls_out
                else:
                    message.pop("tool_calls", None)

            normalized.append(message)
        return normalized

    async def native_chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        """Call the backend's native Ollama /api/chat endpoint directly.

        This is used for non-streaming tool calls, where LiteLLM's Ollama
        normalization can drop native tool-call responses.
        """
        model_entry = self._model_entry(model)
        if model_entry is None:
            raise RuntimeError(f"unknown model for native chat: {model}")

        call_extra = dict(extra or {})
        api_base = (getattr(model_entry, "api_base", "") or "").rstrip("/")
        if not api_base:
            raise RuntimeError(f"missing api_base for native chat model: {model}")

        payload: Dict[str, Any] = {
            "model": getattr(model_entry, "tag", model),
            "messages": self._native_chat_messages(messages),
            "stream": False,
        }
        extra_body = call_extra.get("extra_body")
        if isinstance(extra_body, dict):
            options = extra_body.get("options")
            if isinstance(options, dict) and options:
                payload["options"] = options
        if call_extra.get("tools"):
            payload["tools"] = call_extra["tools"]
        if call_extra.get("tool_choice") is not None:
            payload["tool_choice"] = call_extra["tool_choice"]

        def _post_chat() -> Dict[str, Any]:
            from urllib.error import HTTPError, URLError
            from urllib.request import Request, urlopen

            body = json.dumps(payload).encode("utf-8")
            request = Request(
                f"{api_base}/api/chat",
                data=body,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urlopen(request, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
            except HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"native Ollama HTTP {exc.code}: {raw}") from exc
            except socket.timeout as exc:
                raise TimeoutError(f"native Ollama timed out after {timeout:.1f} seconds") from exc
            except URLError as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, socket.timeout):
                    raise TimeoutError(f"native Ollama timed out after {timeout:.1f} seconds") from exc
                raise RuntimeError(f"native Ollama URL error: {reason}") from exc

            try:
                return json.loads(raw) if raw else {}
            except Exception as exc:
                raise RuntimeError(f"native Ollama returned invalid JSON: {raw[:500]}") from exc

        return await asyncio.wait_for(
            asyncio.to_thread(_post_chat),
            timeout=timeout + 2.0,
        )

    def native_chat_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: float = 180.0,
    ):
        """Stream the backend's native Ollama /api/chat endpoint directly."""
        model_entry = self._model_entry(model)
        if model_entry is None:
            raise RuntimeError(f"unknown model for native chat stream: {model}")

        call_extra = dict(extra or {})
        api_base = (getattr(model_entry, "api_base", "") or "").rstrip("/")
        if not api_base:
            raise RuntimeError(f"missing api_base for native chat stream model: {model}")

        payload: Dict[str, Any] = {
            "model": getattr(model_entry, "tag", model),
            "messages": self._native_chat_messages(messages),
            "stream": True,
        }
        extra_body = call_extra.get("extra_body")
        if isinstance(extra_body, dict):
            options = extra_body.get("options")
            if isinstance(options, dict) and options:
                payload["options"] = options
        if call_extra.get("tools"):
            payload["tools"] = call_extra["tools"]
        if call_extra.get("tool_choice") is not None:
            payload["tool_choice"] = call_extra["tool_choice"]

        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{api_base}/api/chat",
            data=body,
            headers={
                "Accept": "application/x-ndjson,application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception as exc:
                        raise RuntimeError(f"native Ollama stream returned invalid JSON: {line[:500]}") from exc
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"native Ollama HTTP {exc.code}: {raw}") from exc
        except socket.timeout as exc:
            raise TimeoutError(f"native Ollama timed out after {timeout:.1f} seconds") from exc
        except URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, socket.timeout):
                raise TimeoutError(f"native Ollama timed out after {timeout:.1f} seconds") from exc
            raise RuntimeError(f"native Ollama URL error: {reason}") from exc


# ---------------------------------------------------------------------------
# Response extraction helpers
# ---------------------------------------------------------------------------

def extract_choice_text(resp: Any) -> str:
    """Extract the assistant text from a non-streaming completion response."""
    try:
        choice0 = resp.choices[0] if hasattr(resp, "choices") else resp.get("choices", [None])[0]
    except Exception:
        choice0 = None

    if choice0 is None:
        try:
            if isinstance(resp, dict):
                msg = resp.get("message", {})
                if isinstance(msg, dict):
                    c = msg.get("content")
                    if isinstance(c, str):
                        return c
            elif hasattr(resp, "message"):
                msg = resp.message
                if isinstance(msg, dict):
                    c = msg.get("content")
                    if isinstance(c, str):
                        return c
                elif hasattr(msg, "content") and isinstance(msg.content, str):
                    return msg.content
        except Exception:
            pass
        return ""

    # dict-style
    if isinstance(choice0, dict):
        msg = choice0.get("message", {})
        c = msg.get("content") if isinstance(msg, dict) else ""
        if isinstance(c, str):
            return c
        return ""

    # object-style
    try:
        if hasattr(choice0, "message"):
            m = choice0.message
            if hasattr(m, "content") and isinstance(m.content, str):
                return m.content
            if isinstance(m, dict):
                return m.get("content", "")
    except Exception:
        pass
    return ""


def extract_tool_calls(resp: Any) -> Tuple[List[Dict[str, Any]], str]:
    """Extract tool_calls from a non-streaming completion response.

    Returns (tool_calls_list, done_reason).
    """
    try:
        choice0 = resp.choices[0] if hasattr(resp, "choices") else resp.get("choices", [None])[0]
    except Exception:
        return [], "stop"

    choice_msg = None
    try:
        choice_msg = choice0.message if hasattr(choice0, "message") else (choice0.get("message", {}) if isinstance(choice0, dict) else {})
    except Exception:
        pass

    raw_tool_calls = None
    if choice_msg is not None:
        try:
            raw_tool_calls = choice_msg.get("tool_calls", None) if isinstance(choice_msg, dict) else getattr(choice_msg, "tool_calls", None)
        except Exception:
            pass
    if raw_tool_calls is None:
        try:
            if isinstance(resp, dict):
                msg = resp.get("message")
                if isinstance(msg, dict):
                    raw_tool_calls = msg.get("tool_calls", None)
            elif hasattr(resp, "message"):
                msg = resp.message
                if isinstance(msg, dict):
                    raw_tool_calls = msg.get("tool_calls", None)
                else:
                    raw_tool_calls = getattr(msg, "tool_calls", None)
        except Exception:
            pass

    if not raw_tool_calls or len(raw_tool_calls) == 0:
        return [], "stop"

    tool_calls_out: List[Dict[str, Any]] = []
    for tc in raw_tool_calls:
        tc_id = ""
        tc_name = ""
        tc_args = "{}"
        try:
            tc_id = tc.id if hasattr(tc, "id") else (tc.get("id", "") if isinstance(tc, dict) else "")
        except Exception:
            pass
        try:
            fn = tc.function if hasattr(tc, "function") else (tc.get("function", {}) if isinstance(tc, dict) else {})
            tc_name = fn.name if hasattr(fn, "name") else (fn.get("name", "") if isinstance(fn, dict) else "")
            tc_args = fn.arguments if hasattr(fn, "arguments") else (fn.get("arguments", "{}") if isinstance(fn, dict) else "{}")
        except Exception:
            pass
        if isinstance(tc_args, (dict, list)):
            try:
                tc_args = json.dumps(tc_args, separators=(",", ":"))
            except Exception:
                tc_args = str(tc_args)
        tool_calls_out.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": tc_name, "arguments": str(tc_args)},
        })
    return tool_calls_out, "tool_calls"


def _content_to_text(value: Any) -> str:
    """Best-effort conversion of OpenAI/Ollama content payloads to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            item_text = _content_to_text(item)
            if item_text:
                parts.append(item_text)
        return "".join(parts)
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
        content = value.get("content")
        if content is not None:
            content_text = _content_to_text(content)
            if content_text:
                return content_text
        value_field = value.get("value")
        if isinstance(value_field, str):
            return value_field
        delta = value.get("delta")
        if delta is not None:
            delta_text = _content_to_text(delta)
            if delta_text:
                return delta_text
        return ""
    try:
        text_attr = getattr(value, "text", None)
        if isinstance(text_attr, str):
            return text_attr
    except Exception:
        pass
    try:
        content_attr = getattr(value, "content", None)
        if content_attr is not None:
            content_text = _content_to_text(content_attr)
            if content_text:
                return content_text
    except Exception:
        pass
    try:
        value_attr = getattr(value, "value", None)
        if isinstance(value_attr, str):
            return value_attr
    except Exception:
        pass
    return ""


def extract_stream_chunk_text(chunk: Any) -> str:
    """Extract delta text from a streaming chunk."""
    if isinstance(chunk, dict):
        chunk_dict = chunk
    elif hasattr(chunk, "model_dump"):
        chunk_dict = chunk.model_dump()
    elif hasattr(chunk, "dict"):
        chunk_dict = chunk.dict()
    else:
        return ""

    def _extract_text_like(obj: Any) -> str:
        if obj is None:
            return ""
        if isinstance(obj, str):
            return obj
        if isinstance(obj, dict):
            msg = obj.get("message")
            if isinstance(msg, dict):
                c = _content_to_text(msg.get("content"))
                if c:
                    return c
            c = _content_to_text(obj.get("content"))
            if c:
                return c
            t = _content_to_text(obj.get("text"))
            if t:
                return t
            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                return _extract_text_like(choices[0])
            delta = obj.get("delta")
            if isinstance(delta, dict):
                c2 = _content_to_text(delta.get("content"))
                if c2:
                    return c2
            return ""
        try:
            if hasattr(obj, "content"):
                c3 = _content_to_text(obj.content)
                if c3:
                    return c3
        except Exception:
            pass
        try:
            if hasattr(obj, "message"):
                m = obj.message
                if isinstance(m, dict):
                    c = _content_to_text(m.get("content"))
                    if c:
                        return c
                if hasattr(m, "content"):
                    c4 = _content_to_text(m.content)
                    if c4:
                        return c4
        except Exception:
            pass
        try:
            if hasattr(obj, "delta"):
                d = obj.delta
                if isinstance(d, dict):
                    c5 = _content_to_text(d.get("content"))
                    if c5:
                        return c5
                elif hasattr(d, "content"):
                    c6 = _content_to_text(d.content)
                    if c6:
                        return c6
        except Exception:
            pass
        return ""

    try:
        choices = chunk_dict.get("choices") or []
        if choices:
            choice_text = _extract_text_like(choices[0])
            if isinstance(choice_text, str) and choice_text:
                return choice_text
    except Exception:
        pass

    try:
        chunk_text = _extract_text_like(chunk_dict)
        if isinstance(chunk_text, str) and chunk_text:
            return chunk_text
    except Exception:
        pass
    return ""


def extract_stream_chunk_tool_calls(chunk: Any) -> List[Dict[str, Any]]:
    """Extract tool_call deltas from a streaming chunk."""
    if isinstance(chunk, dict):
        chunk_dict = chunk
    elif hasattr(chunk, "model_dump"):
        chunk_dict = chunk.model_dump()
    elif hasattr(chunk, "dict"):
        chunk_dict = chunk.dict()
    else:
        return []

    try:
        choices = chunk_dict.get("choices") or []
        raw_stc = None
        if choices:
            delta = choices[0].get("delta", {}) if isinstance(choices[0], dict) else {}
            raw_stc = delta.get("tool_calls", None)
        if raw_stc is None:
            msg = chunk_dict.get("message")
            if isinstance(msg, dict):
                raw_stc = msg.get("tool_calls", None)
        if not raw_stc or not isinstance(raw_stc, list):
            return []
        result: List[Dict[str, Any]] = []
        for stc in raw_stc:
            tc_id = ""
            tc_name = ""
            tc_args = ""
            try:
                if isinstance(stc, dict):
                    tc_id = stc.get("id", "")
                    fn = stc.get("function", {})
                    tc_name = fn.get("name", "") if isinstance(fn, dict) else ""
                    tc_args = fn.get("arguments", "") if isinstance(fn, dict) else ""
                elif hasattr(stc, "id"):
                    tc_id = stc.id
                    fn = getattr(stc, "function", None)
                    if fn:
                        tc_name = getattr(fn, "name", "")
                        tc_args = getattr(fn, "arguments", "")
            except Exception:
                pass
            result.append({
                "index": 0,
                "id": tc_id,
                "type": "function",
                "function": {"name": tc_name, "arguments": tc_args},
            })
        return result
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Performance stats builder
# ---------------------------------------------------------------------------

def build_perf_stats(
    *,
    model: str,
    base_model: Optional[str],
    stream: bool,
    prompt_tokens: int,
    completion_tokens: int,
    thinking_tokens: int,
    t_request_start: float,
    t_model_start: float,
    t_first_token: Optional[float],
    context_limit: Optional[int],
    context_window_used: int,
    ctx_debug: Optional[dict],
) -> Dict[str, Any]:
    """Build Ollama-compatible performance stats dict."""
    now = time.perf_counter()
    total_service_time_s = max(0.0, now - t_request_start)
    total_duration_ns = int(total_service_time_s * 1_000_000_000)

    if t_first_token is not None:
        prompt_eval_s = max(0.0, t_first_token - t_model_start)
        eval_s = max(0.0, now - t_first_token)
        time_to_first = max(0.0, t_first_token - t_model_start)
    else:
        prompt_eval_s = 0.0
        eval_s = max(0.0, now - t_model_start)
        time_to_first = None

    prompt_eval_duration_ns = int(prompt_eval_s * 1_000_000_000)
    eval_duration_ns = int(eval_s * 1_000_000_000)

    tokens_per_second = None
    if completion_tokens > 0 and eval_s > 0:
        tokens_per_second = completion_tokens / eval_s

    perf: Dict[str, Any] = {
        "model": model,
        "base_model": base_model,
        "stream": stream,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "thinking_tokens": int(thinking_tokens),
        "total_tokens_used": int(prompt_tokens + completion_tokens + thinking_tokens),
        "model_compute_time": max(0.0, now - t_model_start),
        "total_service_time": total_service_time_s,
        "context_limit": context_limit,
        "context_window_used": int(context_window_used),
    }
    if time_to_first is not None:
        perf["time_to_first_token"] = time_to_first
    if tokens_per_second is not None:
        perf["tokens_per_second"] = tokens_per_second
    if ctx_debug:
        perf["context_escalation"] = ctx_debug

    perf.update({
        "total_duration": int(total_duration_ns),
        "load_duration": 0,
        "prompt_eval_count": int(prompt_tokens),
        "prompt_eval_duration": int(prompt_eval_duration_ns),
        "eval_count": int(completion_tokens),
        "eval_duration": int(eval_duration_ns),
    })
    return perf


__all__ = [
    "LiteLLMTransport",
    "build_model_list",
    "build_perf_stats",
    "extract_choice_text",
    "extract_tool_calls",
    "extract_stream_chunk_text",
    "extract_stream_chunk_tool_calls",
]
