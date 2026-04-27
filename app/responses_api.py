"""OpenAI-compatible Responses API endpoint handlers.

Implements /v1/responses and related response retrieval.
"""

from __future__ import annotations

import ast
import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request as FastAPIRequest
from fastapi.responses import JSONResponse, StreamingResponse

from app.schemas import OpenAIResponsesRequest

router = APIRouter()
logger = logging.getLogger("ollama-router.responses_api")


def _now_created_at() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _openai_error(message: str, *, err_type: str = "server_error", status_code: int = 500) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"message": message, "type": err_type}})


def _sse_event(event_name: str, payload: Any) -> str:
    return (
        f"event: {event_name}\n"
        f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"
    )


def _tool_call_key(tool_call: Dict[str, Any], index: int) -> str:
    fn = tool_call.get("function") if isinstance(tool_call, dict) else {}
    name = fn.get("name", "") if isinstance(fn, dict) else ""
    tc_id = tool_call.get("id", "") if isinstance(tool_call, dict) else ""
    return tc_id or f"{index}:{name}"


def _tool_call_item(tool_call: Dict[str, Any], *, item_id: str, status: str, arguments: Optional[str] = None) -> Dict[str, Any]:
    fn = tool_call.get("function") if isinstance(tool_call, dict) else {}
    name = fn.get("name", "") if isinstance(fn, dict) else ""
    call_id = tool_call.get("id", "") if isinstance(tool_call, dict) else ""
    raw_arguments = _tool_arguments_text(fn.get("arguments", "")) if isinstance(fn, dict) else ""
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id or item_id,
        "name": name,
        "arguments": raw_arguments if arguments is None else arguments,
    }


def _tool_arguments_text(value: Any) -> str:
    """Normalize tool-call arguments to compact JSON text when possible."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                continue
            try:
                return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                return str(parsed)
        return text
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return str(value)


def _extract_message_tool_calls(obj: Any) -> List[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return []
    msg = obj.get("message")
    if not isinstance(msg, dict):
        return []
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        out.append({
            "id": tc.get("id", ""),
            "type": "function",
            "function": {
                "name": tc.get("function", {}).get("name", "") if isinstance(tc.get("function"), dict) else "",
                "arguments": _tool_arguments_text(tc.get("function", {}).get("arguments", "")) if isinstance(tc.get("function"), dict) else "",
            },
        })
    return out


def _merge_argument_delta(existing: str, incoming: str) -> str:
    if not incoming:
        return ""
    if not existing:
        return incoming
    if incoming.startswith(existing):
        return incoming[len(existing):]
    if existing.endswith(incoming):
        return ""
    return incoming


def _responses_output(
    text: str,
    tool_calls: List[Dict[str, Any]],
    *,
    item_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }
    ]
    for idx, tc in enumerate(tool_calls, start=1):
        output.append(
            _tool_call_item(
                tc,
                item_id=item_ids[idx - 1] if item_ids and idx - 1 < len(item_ids) else f"fc_{tc.get('id') or idx}",
                status="completed",
            )
        )
    return output


def _responses_input_to_messages(inp: Any) -> list:
    """Convert OpenAI Responses API input to OllamaMessage list."""
    from app.schemas import OllamaMessage, ToolCall, ToolCallFunction

    def _json_text(value: Any) -> str:
        if value is None:
            return ""
        return _tool_arguments_text(value)

    def content_to_text(c: Any) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts: list = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                if isinstance(item, dict):
                    item_type = item.get("type")
                    if item_type in {"input_text", "output_text", "text"}:
                        t = item.get("text")
                        if isinstance(t, str):
                            parts.append(t)
                            continue
                    t = item.get("text")
                    if isinstance(t, str):
                        parts.append(t)
                        continue
                    v = item.get("content")
                    if isinstance(v, str):
                        parts.append(v)
            return "\n".join([p for p in parts if p])
        if isinstance(c, dict):
            item_type = c.get("type")
            if item_type in {"input_text", "output_text", "text"}:
                t = c.get("text")
                if isinstance(t, str):
                    return t
            t = c.get("text")
            if isinstance(t, str):
                return t
            v = c.get("content")
            if isinstance(v, str):
                return v
        return str(c or "")

    messages: list = []

    def append_structured_item(item: Any) -> None:
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type == "function_call":
                name = item.get("name")
                if isinstance(name, str) and name:
                    call_id = str(item.get("call_id") or item.get("id") or f"call_{len(messages) + 1}")
                    messages.append(
                        OllamaMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                ToolCall(
                                    id=call_id,
                                    type="function",
                                    function=ToolCallFunction(
                                        name=name,
                                        arguments=_tool_arguments_text(item.get("arguments", "")),
                                    ),
                                )
                            ],
                        )
                    )
                    return
            if item_type == "function_call_output":
                call_id = item.get("call_id") or item.get("id")
                if isinstance(call_id, str) and call_id:
                    messages.append(
                        OllamaMessage(
                            role="tool",
                            content=_json_text(item.get("output")),
                            tool_call_id=call_id,
                        )
                    )
                    return

            role = item.get("role")
            if isinstance(role, str):
                if role not in ("system", "user", "assistant", "tool"):
                    role = "user"
                msg_kwargs: Dict[str, Any] = {
                    "role": role,
                    "content": content_to_text(item.get("content")),
                }
                if role == "tool":
                    tool_call_id = item.get("tool_call_id") or item.get("call_id")
                    if isinstance(tool_call_id, str) and tool_call_id:
                        msg_kwargs["tool_call_id"] = tool_call_id
                tool_calls = item.get("tool_calls")
                if role == "assistant" and isinstance(tool_calls, list):
                    converted_calls: List[ToolCall] = []
                    for idx, tool_call in enumerate(tool_calls, start=1):
                        if not isinstance(tool_call, dict):
                            continue
                        fn = tool_call.get("function")
                        if not isinstance(fn, dict):
                            continue
                        name = fn.get("name")
                        if not isinstance(name, str) or not name:
                            continue
                        converted_calls.append(
                            ToolCall(
                                id=str(tool_call.get("id") or f"call_{len(messages) + idx}"),
                                type=str(tool_call.get("type") or "function"),
                                function=ToolCallFunction(
                                    name=name,
                                    arguments=_tool_arguments_text(fn.get("arguments", "")),
                                ),
                            )
                        )
                    if converted_calls:
                        msg_kwargs["tool_calls"] = converted_calls
                if msg_kwargs["content"] or msg_kwargs.get("tool_calls") or msg_kwargs.get("tool_call_id"):
                    messages.append(OllamaMessage(**msg_kwargs))
                    return

        txt = content_to_text(item)
        if txt:
            messages.append(OllamaMessage(role="user", content=txt))

    if isinstance(inp, str):
        return [OllamaMessage(role="user", content=inp)]

    if isinstance(inp, list):
        for item in inp:
            append_structured_item(item)
        return messages

    append_structured_item(inp)
    return messages


# ---------------------------------------------------------------------------
# /v1/responses — main responses handler
# ---------------------------------------------------------------------------

@router.post("/v1/responses")
async def responses_handler(req: OpenAIResponsesRequest, request: FastAPIRequest):
    """OpenAI-compatible Responses API endpoint.

    Delegates to the chat endpoint internally, then reformats the output
    as either SSE (streaming) or JSON (non-streaming).
    """
    from app.ollama_api import api_chat, _extract_text_from_obj
    from app.schemas import (
        OllamaChatRequest,
        OllamaTool,
        OllamaToolFunction,
        OllamaToolFunctionParameter,
    )

    app_state = request.app.state
    config = getattr(app_state, "config", None)
    router_state = getattr(app_state, "router_state", None)

    response_id = f"resp_{uuid.uuid4().hex[:24]}"
    created_at = _now_created_at()

    # Convert input to messages
    messages = _responses_input_to_messages(req.input)
    if req.instructions:
        from app.schemas import OllamaMessage

        messages.insert(0, OllamaMessage(role="system", content=req.instructions))
    if not messages:
        return _openai_error("input must not be empty", err_type="invalid_request_error", status_code=400)

    input_item_types: List[str] = []
    if isinstance(req.input, list):
        for item in req.input:
            if isinstance(item, dict):
                item_type = item.get("type")
                if isinstance(item_type, str) and item_type:
                    input_item_types.append(item_type)
    elif isinstance(req.input, dict):
        item_type = req.input.get("type")
        if isinstance(item_type, str) and item_type:
            input_item_types.append(item_type)

    logger.info(
        "responses_request_shape tool_choice=%r previous_response_id=%r parallel_tool_calls=%r max_output_tokens=%r input_item_types=%s extra_keys=%s",
        req.tool_choice,
        req.previous_response_id,
        req.parallel_tool_calls,
        req.max_output_tokens,
        input_item_types,
        sorted((req.model_extra or {}).keys()),
    )

    # Build chat request options
    options: Dict[str, Any] = {}
    if req.temperature is not None:
        options["temperature"] = float(req.temperature)
    if req.max_output_tokens is not None:
        options["num_predict"] = int(req.max_output_tokens)

    # Convert OpenAI-style tools to OllamaTool format
    v1_tools = None
    if req.tools:
        v1_tools = []
        for vt in req.tools:
            fn = vt.function
            if fn is None:
                continue
            v1_tools.append(OllamaTool(
                type=vt.type,
                function=OllamaToolFunction(
                    name=fn.name,
                    description=fn.description,
                    parameters=OllamaToolFunctionParameter(
                        type="object",
                        properties=fn.parameters.get("properties", {}) if isinstance(fn.parameters, dict) else None,
                        required=fn.parameters.get("required", []) if isinstance(fn.parameters, dict) else None,
                    ) if isinstance(fn.parameters, dict) else None,
                ),
            ))

    public_model = config.public_model_name if config else "Imbrulo_Equilibrato:latest"
    chat_req = OllamaChatRequest(
        model=req.model or public_model,
        messages=messages,
        stream=bool(req.stream),
        options=options or None,
        keep_alive=None,
        tools=v1_tools,
        tool_choice=req.tool_choice,
    )

    # Delegate to the chat handler
    chat_resp = await api_chat(chat_req, request)

    # -- Streaming SSE path --
    if req.stream:
        if not isinstance(chat_resp, StreamingResponse):
            return _openai_error("unexpected router stream response type")

        async def sse_stream():
            created_obj = {
                "id": response_id,
                "object": "response",
                "created_at": created_at,
                "model": req.model or public_model,
                "status": "in_progress",
            }
            yield _sse_event("response.created", {"type": "response.created", "response": created_obj})
            yield _sse_event("response.in_progress", {"type": "response.in_progress", "response": created_obj})

            acc = ""
            buffer = ""
            final_model = req.model or public_model
            final_perf: Optional[Dict[str, Any]] = None
            item_id = f"msg_{response_id}"
            output_item_announced = True
            stream_tool_calls: List[Dict[str, Any]] = []
            stream_tool_state: Dict[str, Dict[str, Any]] = {}

            yield _sse_event(
                "response.output_item.added",
                {"type": "response.output_item.added", "response_id": response_id, "output_index": 0,
                 "item": {"id": item_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []}},
            )
            yield _sse_event(
                "response.content_part.added",
                {"type": "response.content_part.added", "response_id": response_id, "item_id": item_id,
                 "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": ""}},
            )

            def _process_stream_obj(obj: Dict[str, Any]) -> List[str]:
                nonlocal acc, final_model, final_perf, output_item_announced
                out_events: List[str] = []
                try:
                    final_model = obj.get("model", final_model)
                except Exception:
                    pass

                done = bool(obj.get("done", False))
                delta = _extract_text_from_obj(obj)

                if isinstance(delta, str) and delta:
                    acc += delta
                    out_events.append(_sse_event(
                        "response.output_text.delta",
                        {"type": "response.output_text.delta", "response_id": response_id, "item_id": item_id,
                         "output_index": 0, "content_index": 0, "delta": delta},
                    ))

                for idx, tool_call in enumerate(_extract_message_tool_calls(obj)):
                    key = _tool_call_key(tool_call, idx)
                    state = stream_tool_state.get(key)
                    if state is None:
                        fc_item_id = f"fc_{response_id}_{len(stream_tool_calls)}"
                        state = {
                            "item_id": fc_item_id,
                            "tool_call": {
                                "id": tool_call.get("id", ""),
                                "type": tool_call.get("type", "function"),
                                "function": {
                                    "name": tool_call.get("function", {}).get("name", "") if isinstance(tool_call.get("function"), dict) else "",
                                    "arguments": "",
                                },
                            },
                        }
                        stream_tool_state[key] = state
                        stream_tool_calls.append(state["tool_call"])
                        out_events.append(_sse_event(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "response_id": response_id,
                                "output_index": len(stream_tool_calls),
                                "item": _tool_call_item(
                                    state["tool_call"],
                                    item_id=fc_item_id,
                                    status="in_progress",
                                    arguments="",
                                ),
                            },
                        ))

                    incoming_args = ""
                    fn = tool_call.get("function")
                    if isinstance(fn, dict):
                        incoming_args = str(fn.get("arguments", "") or "")
                    accumulated_args = state["tool_call"]["function"]["arguments"]
                    delta_args = _merge_argument_delta(accumulated_args, incoming_args)
                    if delta_args:
                        state["tool_call"]["function"]["arguments"] = accumulated_args + delta_args
                        out_events.append(_sse_event(
                            "response.function_call_arguments.delta",
                            {
                                "type": "response.function_call_arguments.delta",
                                "response_id": response_id,
                                "item_id": state["item_id"],
                                "output_index": stream_tool_calls.index(state["tool_call"]) + 1,
                                "delta": delta_args,
                            },
                        ))

                if done:
                    perf = obj.get("x_router_perf")
                    if isinstance(perf, dict):
                        final_perf = perf
                return out_events

            try:
                async for chunk in chat_resp.body_iterator:
                    if isinstance(chunk, bytes):
                        piece = chunk.decode("utf-8", errors="replace")
                    else:
                        piece = str(chunk)
                    buffer += piece
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        for evt_line in _process_stream_obj(obj):
                            yield evt_line
            except Exception as e:
                err = {
                    "type": "response.error",
                    "response_id": response_id,
                    "error": {"message": str(e), "type": "server_error"},
                }
                yield _sse_event("response.error", err)
                yield "data: [DONE]\n\n"
                return

            # Process any final unterminated NDJSON line
            tail = buffer.strip()
            if tail:
                try:
                    tail_obj = json.loads(tail)
                    for evt_line in _process_stream_obj(tail_obj):
                        yield evt_line
                except Exception:
                    pass

            # Build completed response
            include_perf = getattr(config, "include_x_router_perf", True) if config else True
            completed = {
                "id": response_id,
                "object": "response",
                "created_at": _now_created_at(),
                "model": final_model,
                "status": "completed",
                "output": _responses_output(
                    acc,
                    stream_tool_calls,
                    item_ids=[
                        state["item_id"]
                        for state in stream_tool_state.values()
                        if isinstance(state, dict) and isinstance(state.get("item_id"), str)
                    ],
                ),
                "output_text": acc,
            }
            if include_perf and isinstance(final_perf, dict):
                completed["x_router_perf"] = final_perf
            if isinstance(req.metadata, dict):
                completed["metadata"] = req.metadata

            if router_state and hasattr(router_state, "responses"):
                router_state.responses.put(response_id, completed)

            if output_item_announced:
                yield _sse_event(
                    "response.content_part.done",
                    {"type": "response.content_part.done", "response_id": response_id, "item_id": item_id,
                     "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": acc}},
                )
                yield _sse_event(
                    "response.output_item.done",
                    {"type": "response.output_item.done", "response_id": response_id, "output_index": 0,
                     "item": {"id": item_id, "type": "message", "role": "assistant", "status": "completed"}},
                )
            for idx, tool_call in enumerate(stream_tool_calls, start=1):
                state = stream_tool_state.get(_tool_call_key(tool_call, idx - 1))
                item_id_value = state["item_id"] if isinstance(state, dict) else f"fc_{response_id}_{idx - 1}"
                arguments = tool_call.get("function", {}).get("arguments", "") if isinstance(tool_call.get("function"), dict) else ""
                yield _sse_event(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "response_id": response_id,
                        "item_id": item_id_value,
                        "output_index": idx,
                        "arguments": arguments,
                    },
                )
                yield _sse_event(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "response_id": response_id,
                        "output_index": idx,
                        "item": _tool_call_item(
                            tool_call,
                            item_id=item_id_value,
                            status="completed",
                            arguments=arguments,
                        ),
                    },
                )
            yield _sse_event(
                "response.output_text.done",
                {"type": "response.output_text.done", "response_id": response_id, "text": acc,
                 "output_index": 0, "content_index": 0},
            )
            yield _sse_event("response.completed", {"type": "response.completed", "response": completed})
            yield "data: [DONE]\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(sse_stream(), media_type="text/event-stream", headers=headers)

    # -- Non-streaming JSON path --
    if not isinstance(chat_resp, JSONResponse):
        return _openai_error("unexpected router response type")

    try:
        body = chat_resp.body.decode("utf-8", errors="replace")
        data = json.loads(body)
    except Exception as e:
        return _openai_error(f"invalid upstream response: {str(e)}")

    if int(chat_resp.status_code) >= 400:
        err = data.get("error")
        if isinstance(err, dict):
            return JSONResponse(status_code=chat_resp.status_code, content={"error": err})
        return _openai_error(str(err or data or "upstream error"), status_code=chat_resp.status_code)

    text = _extract_text_from_obj(data)
    tool_calls = _extract_message_tool_calls(data)

    include_perf = getattr(config, "include_x_router_perf", True) if config else True
    out: Dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": _now_created_at(),
        "model": data.get("model", req.model or public_model),
        "status": "completed",
        "output": _responses_output(text, tool_calls),
        "output_text": text,
    }
    if include_perf and isinstance(data.get("x_router_perf"), dict):
        out["x_router_perf"] = data["x_router_perf"]
    if isinstance(req.metadata, dict):
        out["metadata"] = req.metadata

    if router_state and hasattr(router_state, "responses"):
        router_state.responses.put(response_id, out)

    return JSONResponse(status_code=chat_resp.status_code, content=out)


@router.get("/v1/responses/{response_id}")
async def get_response(response_id: str, request: FastAPIRequest):
    """Retrieve a previously stored response."""
    router_state = getattr(request.app.state, "router_state", None)
    if not router_state:
        return _openai_error("response store not available", status_code=503)

    obj = router_state.responses.get(response_id)
    if obj is None:
        return _openai_error("response not found", err_type="not_found", status_code=404)

    return JSONResponse(content=obj)


# ---------------------------------------------------------------------------
# /v1/models — model listing
# ---------------------------------------------------------------------------

@router.get("/v1/models")
async def v1_models(request: FastAPIRequest):
    """OpenAI-compatible model listing."""
    config = getattr(request.app.state, "config", None)
    public_model = config.public_model_name if config else "Imbrulo_Equilibrato:latest"

    return JSONResponse(content={
        "object": "list",
        "data": [
            {
                "id": public_model,
                "object": "model",
                "created": 0,
                "owned_by": "router",
            }
        ],
    })


__all__ = [
    "router",
    "_responses_input_to_messages",
    "_openai_error",
    "_sse_event",
    "_now_created_at",
]
