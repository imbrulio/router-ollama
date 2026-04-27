"""Ollama-native API endpoint handlers.

Implements /api/chat, /api/generate, /api/tags, /api/ps, /api/version,
and the root health endpoint.  Chat and generate handlers now execute
requests through the LiteLLM transport layer when available, with full
non-streaming, streaming (NDJSON), retry/fallback, and tool-call support.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import APIRouter, Request as FastAPIRequest
from fastapi.responses import JSONResponse, StreamingResponse

from app.schemas import OllamaChatRequest, OllamaGenerateRequest, OllamaMessage
from app.transport import (
    build_perf_stats,
    extract_choice_text,
    extract_stream_chunk_text,
    extract_stream_chunk_tool_calls,
    extract_tool_calls,
)

router = APIRouter()
logger = logging.getLogger("ollama-router.ollama_api")


def _now_created_at() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_text_from_obj(obj: Any) -> str:
    """Best-effort text extraction across LiteLLM/OpenAI/Ollama-shaped payloads."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        msg = obj.get("message")
        if isinstance(msg, dict):
            c = msg.get("content")
            if isinstance(c, str):
                return c
        c = obj.get("content")
        if isinstance(c, str):
            return c
        t = obj.get("text")
        if isinstance(t, str):
            return t
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            return _extract_text_from_obj(choices[0])
        delta = obj.get("delta")
        if isinstance(delta, dict):
            c2 = delta.get("content")
            if isinstance(c2, str):
                return c2
        return ""
    try:
        if hasattr(obj, "content") and isinstance(obj.content, str):
            return obj.content
    except Exception:
        pass
    try:
        if hasattr(obj, "message"):
            m = obj.message
            if isinstance(m, dict):
                c = m.get("content")
                if isinstance(c, str):
                    return c
            if hasattr(m, "content") and isinstance(m.content, str):
                return m.content
    except Exception:
        pass
    return ""


def _messages_to_token_text(messages: List[OllamaMessage]) -> str:
    parts = []
    for m in messages:
        s = m.role.upper() + ": " + (m.content or "")
        if m.tool_calls:
            for tc in m.tool_calls:
                fn = tc.function
                s += f" [tool_call: {fn.name}({fn.arguments})]"
        parts.append(s)
    return "\n\n".join(parts)


def _rfc3339_from_ts(ts: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _sanitize_semverish(version: str, fallback: str = "0.0.0") -> str:
    """Normalize a version string to semver-ish format."""
    if not isinstance(version, str):
        return fallback
    v = version.strip()
    if not v:
        return fallback
    if v.startswith("v") and len(v) > 1 and v[1].isdigit():
        v = v[1:]
    if not v[0].isdigit():
        return fallback
    return v


def _is_timeout_error(err: Exception) -> bool:
    if isinstance(err, (TimeoutError, asyncio.TimeoutError)):
        return True
    err_s = str(err).lower()
    return "timed out" in err_s or "timeout" in err_s


def _is_cloud_unavailable_error(err: Exception) -> bool:
    if _is_timeout_error(err):
        return True
    err_s = str(err).lower()
    markers = (
        "429",
        "503",
        "quota",
        "rate limit",
        "too many requests",
        "usage limit",
        "session usage limit",
        "requires a subscription",
        "service unavailable",
        "temporarily unavailable",
        "connection refused",
        "connection reset",
        "connection error",
        "network is unreachable",
        "name or service not known",
    )
    return any(marker in err_s for marker in markers)


def _is_invalid_request_error(err: Exception) -> bool:
    err_s = str(err).lower()
    markers = (
        "http 400",
        "invalid_request",
        "invalid request",
        "can't find closing '}' symbol",
        "parse error",
        "json decode",
        "validation error",
    )
    return any(marker in err_s for marker in markers)


def _merge_request_options(*, model_num_ctx: int, request_options: Any) -> Dict[str, Any]:
    """Merge backend defaults with request options.

    This preserves the chosen backend's configured ``num_ctx`` unless the
    caller explicitly overrides it in request options.
    """
    merged: Dict[str, Any] = {}
    if isinstance(model_num_ctx, int) and model_num_ctx > 0:
        merged["num_ctx"] = model_num_ctx
    if isinstance(request_options, dict):
        merged.update(request_options)
    return merged


def _timeout_for_model(
    *,
    config: Any,
    model_name: str,
    local_models: List[str],
    cloud_model: str,
    stream: bool,
    requested_timeout: float,
    local_timeout_override: Optional[float] = None,
) -> float:
    timeout = float(requested_timeout)
    if not config:
        return timeout
    if model_name in local_models:
        if local_timeout_override is not None and float(local_timeout_override) > 0:
            return float(local_timeout_override)
        local_cap = config.local_stream_timeout if stream else config.local_nonstream_timeout
        wait_budget = getattr(config, "local_wait_timeout_before_cloud", 0.0)
        if wait_budget > 0 and cloud_model and cloud_model != model_name:
            local_cap = min(float(local_cap), float(wait_budget))
        return min(timeout, float(local_cap))
    if model_name == cloud_model:
        cloud_cap = config.cloud_stream_timeout if stream else config.cloud_nonstream_timeout
        return min(timeout, float(cloud_cap))
    return timeout


def _record_generation_failure(
    *,
    config: Any,
    health_store: Any,
    model_name: str,
    err: Exception,
    stream: bool,
    local_models: List[str],
) -> None:
    if not health_store:
        return
    affects_health = True
    if model_name in local_models:
        affects_health = bool(getattr(config, "backend_generation_failures_affect_health", False))
    health_store.record_failure(
        model_name,
        err,
        stream=stream,
        local_models=local_models,
        affects_health=affects_health,
    )


def _choose_retry_model(
    *,
    backend_selector: Any,
    current_model: str,
    err: Exception,
    stream: bool,
    local_models: List[str],
    cloud_model: str,
) -> Tuple[str, str]:
    if current_model in local_models and _is_timeout_error(err):
        return cloud_model, "local_wait_budget_exceeded"
    if _is_invalid_request_error(err):
        return current_model, "invalid_request_no_retry"
    if backend_selector:
        return backend_selector.fallback_after_failure(
            current_model,
            stream=stream,
            local_models=local_models,
            cloud_model=cloud_model,
        )
    return cloud_model, "no_selector"


def _choose_local_requeue_model(
    *,
    backend_selector: Any,
    stream: bool,
    local_models: List[str],
    cloud_model: str,
) -> Tuple[Optional[str], Dict[str, Any]]:
    if backend_selector:
        return backend_selector.choose_local(
            stream=stream,
            local_models=local_models,
            cloud_model=cloud_model,
        )
    if local_models:
        return local_models[0], {"reason": "first_local_no_selector"}
    return None, {"reason": "no_local_models"}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/")
async def root():
    return JSONResponse(content={"ok": True, "service": "ollama-router"})


@router.get("/api/version")
async def api_version(request: FastAPIRequest):
    app_state = request.app.state
    config = getattr(app_state, "config", None)
    upstream_url = config.upstream_ollama_base_url if config else "http://localhost:11434"
    fallback = config.ollama_version_fallback if config else "0.0.0"

    from urllib.request import Request as UrlRequest, urlopen
    from urllib.error import URLError, HTTPError

    url = f"{upstream_url.rstrip('/')}/api/version"
    req = UrlRequest(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=2.0) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            v = data.get("version")
            if isinstance(v, str) and v.strip():
                return JSONResponse(content={"version": _sanitize_semverish(v.strip())})
    except Exception as e:
        metrics = getattr(app_state, "metrics", None)
        if metrics and hasattr(metrics, "emit"):
            metrics.emit("upstream_version_error", url=url, error=str(e))
    return JSONResponse(content={"version": _sanitize_semverish(fallback)})


@router.get("/api/tags")
async def api_tags(request: FastAPIRequest):
    app_state = request.app.state
    config = getattr(app_state, "config", None)
    public_model = config.public_model_name if config else "Imbrulo_Equilibrato:latest"
    model_obj = {
        "name": public_model,
        "model": public_model,
        "modified_at": _now_created_at(),
        "size": 0,
        "digest": "",
        "details": {
            "format": "gguf",
            "family": "router",
            "families": ["router"],
            "parameter_size": "",
            "quantization_level": "",
        },
        "capabilities": {"tools": True},
    }
    return JSONResponse(content={"models": [model_obj]})


@router.get("/api/ps")
async def api_ps(request: FastAPIRequest):
    app_state = request.app.state
    config = getattr(app_state, "config", None)
    router_state = getattr(app_state, "router_state", None)
    ctx_map = {m.name: m.num_ctx for m in config.models} if config else {}
    default_ctx = config.default_model_ctx if config else 8192

    models_out: List[Dict[str, Any]] = []
    if router_state:
        snapshot = router_state.active_models.all_models()
        for name, rec in snapshot.items():
            models_out.append({
                "name": name,
                "model": name,
                "size": int(ctx_map.get(name, default_ctx)),
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": "router",
                    "parameter_size": "",
                    "quantization_level": "",
                },
                "expires_at": _rfc3339_from_ts(rec.get("expires_at", 0.0)),
                "size_vram": 0,
            })
    return JSONResponse(content={"models": models_out})


@router.get("/api/health")
async def api_health(request: FastAPIRequest):
    app_state = request.app.state
    config = getattr(app_state, "config", None)
    router_state = getattr(app_state, "router_state", None)
    metrics = getattr(app_state, "metrics", None)
    return JSONResponse(content={
        "pid": router_state.pid if router_state else 0,
        "hostname": router_state.hostname if router_state else "",
        "started_at": _rfc3339_from_ts(router_state.start_time) if router_state else "",
        "version": "2026-04-26-v1",
        "metrics_db_enabled": metrics.db_enabled if metrics else False,
        "metrics_db_path": metrics.db_path if metrics else "",
        "local_backends": config.local_backend_models if config and hasattr(config, "local_backend_models") else [],
        "cloud_model": config.cloud_model_name if config else "",
    })


# ---------------------------------------------------------------------------
# /api/chat — main chat handler
# ---------------------------------------------------------------------------

@router.post("/api/chat")
async def api_chat(req: OllamaChatRequest, request: FastAPIRequest):
    """Main chat endpoint with full routing, transport, and retry logic."""
    app_state = request.app.state
    config = getattr(app_state, "config", None)
    router_state = getattr(app_state, "router_state", None)
    token_counter = getattr(app_state, "token_counter", None)
    routing_svc = getattr(app_state, "routing_service", None)
    metrics_sink = getattr(app_state, "metrics", None)
    health_store = getattr(app_state, "health_store", None)
    backend_selector = getattr(app_state, "backend_selector", None)
    transport = getattr(app_state, "transport", None)

    session_id = _get_session_id(request, req.options)
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    t_request_start = time.perf_counter()
    created_at = _now_created_at()

    def _diag(event: str, **kwargs: Any) -> None:
        if metrics_sink and hasattr(metrics_sink, "emit"):
            metrics_sink.emit(event, session_id=session_id, request_id=request_id, **kwargs)

    local_models = config.local_backend_models if config else []
    cloud_model = config.cloud_model_name if config else ""

    # Resolve requested model
    requested_raw = req.model or ""
    requested = requested_raw
    if routing_svc:
        requested = routing_svc.normalize_requested_model(requested)

    # Token counting
    token_text = _messages_to_token_text(req.messages)
    prompt_tokens = 0
    prompt_tok_dbg: Dict[str, Any] = {}
    if token_counter:
        prompt_tokens, prompt_tok_dbg = token_counter.count(token_text, family="qwen")

    # Routing decision
    chosen = requested
    thinking_tokens = 0
    classifier_used: Dict[str, Any] = {}
    llm_classifier_result = None
    if routing_svc and requested == "__router__":
        # Attempt LLM classification if enabled and transport is available
        if config and config.classifier_enabled and transport and transport.available:
            try:
                llm_classifier_result = await routing_svc.classify_prompt(
                    req.messages, transport,
                    session_id=session_id, request_id=request_id,
                )
            except Exception as e:
                logger.warning("classify_prompt failed: %s", e)

        chosen, thinking_tokens, classifier_used = routing_svc.choose_model(
            req.messages,
            session_id=session_id,
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            stream=bool(req.stream),
            llm_classifier=llm_classifier_result,
        )

    # Context overflow escalation
    ctx_debug: Dict[str, Any] = {}
    if routing_svc and chosen in local_models:
        chosen, ctx_debug = routing_svc.maybe_escalate_for_context(chosen, prompt_tokens)
        _diag("context_check", **ctx_debug)

    context_limit = transport.model_num_ctx(chosen) if transport else (
        {m.name: m.num_ctx for m in config.models}.get(chosen, config.default_model_ctx) if config else 8192
    )

    # -- Context truncation (with optional summarization) ---------------------
    truncated_messages = req.messages
    truncation_debug: Dict[str, Any] = {}
    if config and config.truncate_enabled and routing_svc:
        from app.truncation import Truncator, TruncationConfig, make_transport_summarizer

        trunc_config = TruncationConfig(
            enabled=config.truncate_enabled,
            target_ctx=config.truncate_target_ctx or context_limit,
            margin_tokens=config.truncate_margin_tokens,
            tail_tokens=config.truncate_tail_tokens,
            use_summary=config.truncate_use_summary,
            summary_tokens=config.truncate_summary_tokens,
            clip_head_chars=config.truncate_clip_head_chars,
            clip_tail_chars=config.truncate_clip_tail_chars,
            clip_marker=config.truncate_clip_marker,
        )
        summarizer = None
        if config.truncate_use_summary and transport and transport.available:
            summarizer = make_transport_summarizer(
                transport,
                model_name=config.local_backend_models[0] if config.local_backend_models else "local-qwen3.6-27b-a",
                summary_tokens=config.truncate_summary_tokens,
                emit_diag=_diag,
                session_id=session_id,
                request_id=request_id,
            )
        truncator = Truncator(
            config=trunc_config,
            token_counter=token_counter,
            summarizer=summarizer,
        )
        budget = max(1, context_limit - config.truncate_margin_tokens)
        truncated_messages, truncation_debug = truncator.truncate(
            req.messages,
            budget_tokens=budget,
            tail_tokens=config.truncate_tail_tokens,
            summary_tokens=config.truncate_summary_tokens,
            session_id=session_id,
            request_id=request_id,
        )
        if truncation_debug.get("truncated"):
            _diag("truncation", **truncation_debug)

    _diag(
        "request_start",
        endpoint="/api/chat",
        model=chosen or requested or requested_raw,
        chosen=chosen,
        stream=bool(req.stream),
        requested_model=requested_raw or requested,
        prompt_tokens=int(prompt_tokens),
        thinking_tokens=int(thinking_tokens),
    )

    # Build extra kwargs for LiteLLM
    extra: Dict[str, Any] = {}
    merged_options = _merge_request_options(
        model_num_ctx=context_limit,
        request_options=req.options,
    )
    if merged_options:
        extra["extra_body"] = {"options": merged_options}
    extra["timeout"] = config.model_timeout_seconds if config else 180.0
    extra["timeout"] = _timeout_for_model(
        config=config,
        model_name=chosen,
        local_models=local_models,
        cloud_model=cloud_model,
        stream=bool(req.stream),
        requested_timeout=float(extra["timeout"]),
    )

    # Tool calling support
    has_tools = bool(req.tools)
    if has_tools:
        lite_tools = [t.model_dump(exclude_none=True) for t in req.tools]
        extra["tools"] = lite_tools
        if req.tool_choice:
            extra["tool_choice"] = req.tool_choice

    # -- Transport not available: stub response --------------------------------
    if not transport or not transport.available:
        return JSONResponse(content={
            "model": chosen or requested,
            "created_at": created_at,
            "message": {"role": "assistant", "content": "[router: endpoint active but LiteLLM backend not yet wired]"},
            "done": True,
            "_routing": {
                "session_id": session_id,
                "request_id": request_id,
                "chosen": chosen,
                "classifier": classifier_used,
                "prompt_tokens": prompt_tokens,
                "thinking_tokens": thinking_tokens,
            },
        })

    call_messages = [m.model_dump() for m in truncated_messages]

    # -- Non-streaming path ---------------------------------------------------
    if not req.stream:
        return await _handle_nonstream(
            transport=transport,
            config=config,
            health_store=health_store,
            backend_selector=backend_selector,
            router_state=router_state,
            model=chosen,
            messages=call_messages,
            extra=extra,
            local_models=local_models,
            cloud_model=cloud_model,
            prompt_tokens=prompt_tokens,
            thinking_tokens=thinking_tokens,
            t_request_start=t_request_start,
            created_at=created_at,
            session_id=session_id,
            request_id=request_id,
            include_perf=config.include_x_router_perf if config else True,
            ctx_debug=ctx_debug,
            context_limit=context_limit,
            _diag=_diag,
        )

    # -- Streaming path (NDJSON) ----------------------------------------------
    return await _handle_stream(
        transport=transport,
        config=config,
        health_store=health_store,
        backend_selector=backend_selector,
        router_state=router_state,
        model=chosen,
        messages=call_messages,
        extra=extra,
        local_models=local_models,
        cloud_model=cloud_model,
        req_messages=req.messages,
        prompt_tokens=prompt_tokens,
        thinking_tokens=thinking_tokens,
        t_request_start=t_request_start,
        created_at=created_at,
        session_id=session_id,
        request_id=request_id,
        include_perf=config.include_x_router_perf if config else True,
        ctx_debug=ctx_debug,
        context_limit=context_limit,
        _diag=_diag,
    )


# ---------------------------------------------------------------------------
# Non-streaming handler
# ---------------------------------------------------------------------------

async def _handle_nonstream(
    *,
    transport: Any,
    config: Any,
    health_store: Any,
    backend_selector: Any,
    router_state: Any,
    model: str,
    messages: List[Dict[str, Any]],
    extra: Dict[str, Any],
    local_models: List[str],
    cloud_model: str,
    prompt_tokens: int,
    thinking_tokens: int,
    t_request_start: float,
    created_at: str,
    session_id: str,
    request_id: str,
    include_perf: bool,
    ctx_debug: Dict[str, Any],
    context_limit: int,
    _diag: Any,
) -> JSONResponse:
    """Execute a non-streaming completion with retry/fallback."""

    async def _run_once(call_model: str, *, local_timeout_override: Optional[float] = None) -> Any:
        call_extra = dict(extra)
        call_extra["timeout"] = _timeout_for_model(
            config=config,
            model_name=call_model,
            local_models=local_models,
            cloud_model=cloud_model,
            stream=False,
            requested_timeout=float(call_extra.get("timeout", getattr(config, "model_timeout_seconds", 180.0))),
            local_timeout_override=local_timeout_override,
        )
        # Track active model
        if router_state:
            router_state.active_models.inc(call_model)
        try:
            use_native_tool_chat = (
                bool(call_extra.get("tools"))
                and bool(getattr(config, "native_ollama_tools_nonstream_enabled", True))
                and hasattr(transport, "native_chat")
            )
            if use_native_tool_chat:
                resp = await transport.native_chat(
                    call_model,
                    messages,
                    extra=call_extra,
                    timeout=float(call_extra.get("timeout", 180.0)),
                )
            else:
                resp = await transport.completion(
                    call_model,
                    messages,
                    extra=call_extra,
                    timeout=float(call_extra.get("timeout", 180.0)),
                )
            # Record success
            if health_store:
                health_store.record_success(call_model, stream=False, local_models=local_models)
            return resp
        except Exception as e:
            _record_generation_failure(
                config=config,
                health_store=health_store,
                model_name=call_model,
                err=e,
                stream=False,
                local_models=local_models,
            )
            raise
        finally:
            if router_state:
                router_state.active_models.dec(call_model)

    t_model_start = time.perf_counter()
    current_model = model
    requeued_after_cloud_failure = False
    initial_error: Optional[str] = None
    resp: Any = None

    while True:
        local_timeout_override = None
        if requeued_after_cloud_failure and current_model in local_models:
            local_timeout_override = float(getattr(config, "local_requeue_timeout_after_cloud_failure", 300.0))

        try:
            resp = await _run_once(current_model, local_timeout_override=local_timeout_override)
            break
        except Exception as e:
            if initial_error is None:
                initial_error = str(e)

            if (
                current_model == cloud_model
                and not requeued_after_cloud_failure
                and bool(getattr(config, "cloud_failure_requeue_to_local_enabled", True))
                and _is_cloud_unavailable_error(e)
            ):
                requeue_model, requeue_debug = _choose_local_requeue_model(
                    backend_selector=backend_selector,
                    stream=False,
                    local_models=local_models,
                    cloud_model=cloud_model,
                )
                if requeue_model and requeue_model != cloud_model:
                    requeue_timeout = float(getattr(config, "local_requeue_timeout_after_cloud_failure", 300.0))
                    _diag(
                        "cloud_unavailable",
                        endpoint="/api/chat",
                        model=current_model,
                        error=str(e),
                        prompt_tokens=int(prompt_tokens),
                        thinking_tokens=int(thinking_tokens),
                    )
                    _diag(
                        "local_requeue",
                        endpoint="/api/chat",
                        failed_model=current_model,
                        retry_model=requeue_model,
                        reason="cloud_unavailable_requeue",
                        error=str(e),
                        wait_budget_seconds=requeue_timeout,
                        selected_active_connections=requeue_debug.get("selected_active"),
                        load_balancer=requeue_debug,
                    )
                    current_model = requeue_model
                    context_limit = transport.model_num_ctx(current_model)
                    requeued_after_cloud_failure = True
                    continue

            if requeued_after_cloud_failure and current_model in local_models:
                _diag(
                    "error_nonstream",
                    endpoint="/api/chat",
                    model=current_model,
                    error=str(e),
                    initial_error=initial_error,
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                )
                return JSONResponse(status_code=500, content={"error": str(e)})

            retry_model, retry_reason = _choose_retry_model(
                backend_selector=backend_selector,
                current_model=current_model,
                err=e,
                stream=False,
                local_models=local_models,
                cloud_model=cloud_model,
            )

            if retry_model != current_model:
                _diag(
                    "backend_retry",
                    endpoint="/api/chat",
                    failed_model=current_model,
                    retry_model=retry_model,
                    reason=retry_reason,
                    error=str(e),
                )
                if retry_model == cloud_model:
                    _diag(
                        "cloud_fallback",
                        endpoint="/api/chat",
                        failed_model=current_model,
                        retry_model=retry_model,
                        reason=retry_reason,
                        error=str(e),
                        wait_budget_seconds=float(getattr(config, "local_wait_timeout_before_cloud", 0.0)),
                    )
                current_model = retry_model
                context_limit = transport.model_num_ctx(current_model)
                continue

            status_code = 500
            err_s = str(e)
            if "requires a subscription" in err_s.lower():
                status_code = 503
            _diag(
                "error_nonstream",
                endpoint="/api/chat",
                model=current_model,
                error=err_s,
                initial_error=initial_error,
                prompt_tokens=int(prompt_tokens),
                thinking_tokens=int(thinking_tokens),
            )
            return JSONResponse(status_code=status_code, content={"error": err_s})

    # Extract response
    completion_text = extract_choice_text(resp)
    tool_calls_out, done_reason = extract_tool_calls(resp)

    if tool_calls_out:
        _diag(
            "tool_calls",
            num_tool_calls=len(tool_calls_out),
            tool_names=[tc["function"]["name"] for tc in tool_calls_out],
            model=current_model,
        )

    # Token counting for completion
    from app.tokens import default_counter
    tc = default_counter()
    completion_tokens, _ = tc.count(completion_text or "", family="qwen")

    perf = build_perf_stats(
        model=current_model,
        base_model=model,
        stream=False,
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        thinking_tokens=int(thinking_tokens),
        t_request_start=t_request_start,
        t_model_start=t_model_start,
        t_first_token=None,
        context_limit=context_limit,
        context_window_used=int(prompt_tokens),
        ctx_debug=ctx_debug,
    )
    _diag("perf", **perf)

    msg_body: Dict[str, Any] = {"role": "assistant", "content": completion_text}
    if tool_calls_out:
        msg_body["tool_calls"] = tool_calls_out

    out: Dict[str, Any] = {
        "model": current_model,
        "created_at": created_at,
        "message": msg_body,
        "done": True,
        "done_reason": done_reason,
        "total_duration": perf["total_duration"],
        "load_duration": perf["load_duration"],
        "prompt_eval_count": perf["prompt_eval_count"],
        "prompt_eval_duration": perf["prompt_eval_duration"],
        "eval_count": perf["eval_count"],
        "eval_duration": perf["eval_duration"],
    }
    if include_perf:
        out["x_router_perf"] = perf

    return JSONResponse(content=out)


# ---------------------------------------------------------------------------
# Streaming handler (NDJSON)
# ---------------------------------------------------------------------------

def _iter_ndjson_stream(
    *,
    transport: Any,
    config: Any,
    health_store: Any,
    backend_selector: Any,
    router_state: Any,
    model: str,
    messages: List[Dict[str, Any]],
    extra: Dict[str, Any],
    local_models: List[str],
    cloud_model: str,
    prompt_tokens: int,
    thinking_tokens: int,
    t_request_start: float,
    created_at: str,
    include_perf: bool,
    ctx_debug: Dict[str, Any],
    context_limit: int,
    _diag: Any,
) -> Iterator[str]:
    """Yield NDJSON chunks for the streaming chat path."""
    stream_progress = {"started": False}
    local_prestart_failure_models: set[str] = set()

    def _stream_once(
        stream_model: str,
        stream_extra: dict,
        *,
        local_timeout_override: Optional[float] = None,
    ):
        t_model_start = time.perf_counter()
        t_first = None
        completion_text_accum: List[str] = []
        saw_tool_call = False
        chunk_summaries: List[Dict[str, Any]] = []
        call_extra = dict(stream_extra)
        call_extra["timeout"] = _timeout_for_model(
            config=config,
            model_name=stream_model,
            local_models=local_models,
            cloud_model=cloud_model,
            stream=True,
            requested_timeout=float(call_extra.get("timeout", getattr(config, "model_timeout_seconds", 180.0))),
            local_timeout_override=local_timeout_override,
        )

        if router_state:
            router_state.active_models.inc(stream_model)
        try:
            use_native_tool_stream = (
                bool(call_extra.get("tools"))
                and bool(getattr(config, "native_ollama_tools_stream_enabled", True))
                and hasattr(transport, "native_chat_stream")
            )
            if use_native_tool_stream:
                chunk_iter = transport.native_chat_stream(
                    stream_model,
                    messages,
                    extra=call_extra,
                    timeout=float(call_extra.get("timeout", 180.0)),
                )
            else:
                chunk_iter = transport.completion_stream(
                    stream_model, messages, extra=call_extra
                )

            for chunk in chunk_iter:
                if isinstance(chunk, dict):
                    chunk_dict = chunk
                elif hasattr(chunk, "model_dump"):
                    chunk_dict = chunk.model_dump()
                elif hasattr(chunk, "dict"):
                    chunk_dict = chunk.dict()
                else:
                    chunk_dict = {"repr": repr(chunk)}

                delta_text = extract_stream_chunk_text(chunk)
                stream_tool_calls = extract_stream_chunk_tool_calls(chunk)
                if len(chunk_summaries) < 5:
                    summary: Dict[str, Any] = {
                        "has_message": isinstance(chunk_dict.get("message"), dict),
                        "has_choices": isinstance(chunk_dict.get("choices"), list),
                        "done": bool(chunk_dict.get("done", False)),
                    }
                    if isinstance(chunk_dict.get("message"), dict):
                        msg = chunk_dict["message"]
                        summary["message_keys"] = sorted(str(k) for k in msg.keys())
                        if "content" in msg:
                            summary["message_content_type"] = type(msg.get("content")).__name__
                        if "thinking" in msg:
                            summary["message_thinking_type"] = type(msg.get("thinking")).__name__
                    choices = chunk_dict.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        first_choice = choices[0]
                        summary["choice_keys"] = sorted(str(k) for k in first_choice.keys())
                        delta = first_choice.get("delta")
                        if isinstance(delta, dict):
                            summary["delta_keys"] = sorted(str(k) for k in delta.keys())
                            if "content" in delta:
                                summary["delta_content_type"] = type(delta.get("content")).__name__
                            if "reasoning_content" in delta:
                                summary["delta_reasoning_type"] = type(delta.get("reasoning_content")).__name__
                    chunk_summaries.append(summary)

                if t_first is None and (delta_text or stream_tool_calls):
                    t_first = time.perf_counter()

                if delta_text:
                    stream_progress["started"] = True
                    completion_text_accum.append(delta_text)
                    payload = {
                        "model": stream_model,
                        "created_at": created_at,
                        "message": {"role": "assistant", "content": delta_text},
                        "done": False,
                    }
                    yield json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
                elif stream_tool_calls:
                    stream_progress["started"] = True
                    saw_tool_call = True
                    for stc in stream_tool_calls:
                        tpayload = {
                            "model": stream_model,
                            "created_at": created_at,
                            "message": {"role": "assistant", "tool_calls": [stc]},
                            "done": False,
                        }
                        yield json.dumps(tpayload, separators=(",", ":"), ensure_ascii=False) + "\n"

            full_completion_text = "".join(completion_text_accum)
            if not full_completion_text.strip() and not saw_tool_call:
                _diag(
                    "empty_stream_completion",
                    endpoint="/api/chat",
                    model=stream_model,
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                    chunk_summaries=chunk_summaries,
                )
                raise RuntimeError("stream completed without assistant text")

            from app.tokens import default_counter
            tc = default_counter()
            completion_tokens, _ = tc.count(
                full_completion_text or "",
                family="qwen",
            )

            perf = build_perf_stats(
                model=stream_model,
                base_model=model,
                stream=True,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                thinking_tokens=int(thinking_tokens),
                t_request_start=t_request_start,
                t_model_start=t_model_start,
                t_first_token=t_first,
                context_limit=context_limit,
                context_window_used=int(prompt_tokens),
                ctx_debug=ctx_debug,
            )
            _diag("perf", **perf)
            if health_store:
                health_store.record_success(stream_model, stream=True, local_models=local_models)

            final_payload = {
                "model": stream_model,
                "created_at": created_at,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "tool_calls" if saw_tool_call and not full_completion_text.strip() else "stop",
                "total_duration": perf["total_duration"],
                "load_duration": perf["load_duration"],
                "prompt_eval_count": perf["prompt_eval_count"],
                "prompt_eval_duration": perf["prompt_eval_duration"],
                "eval_count": perf["eval_count"],
                "eval_duration": perf["eval_duration"],
            }
            if include_perf:
                final_payload["x_router_perf"] = perf

            yield json.dumps(final_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        finally:
            if router_state:
                router_state.active_models.dec(stream_model)

    current_stream_model = model
    requeued_after_cloud_failure = False
    initial_error: Optional[str] = None

    while True:
        local_timeout_override = None
        if requeued_after_cloud_failure and current_stream_model in local_models:
            local_timeout_override = float(getattr(config, "local_requeue_timeout_after_cloud_failure", 300.0))

        try:
            yield from _stream_once(
                current_stream_model,
                extra,
                local_timeout_override=local_timeout_override,
            )
            return
        except Exception as e:
            if initial_error is None:
                initial_error = str(e)
            _record_generation_failure(
                config=config,
                health_store=health_store,
                model_name=current_stream_model,
                err=e,
                stream=True,
                local_models=local_models,
            )
            if current_stream_model in local_models and not stream_progress["started"]:
                local_prestart_failure_models.add(current_stream_model)
            if stream_progress["started"]:
                _diag(
                    "stream_error",
                    endpoint="/api/chat",
                    model=current_stream_model,
                    error=str(e),
                    initial_error=initial_error,
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                )
                err_payload = {
                    "model": current_stream_model,
                    "created_at": created_at,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "error",
                    "error": str(e),
                }
                yield json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
                return

            if (
                current_stream_model == cloud_model
                and not requeued_after_cloud_failure
                and bool(getattr(config, "cloud_failure_requeue_to_local_enabled", True))
                and _is_cloud_unavailable_error(e)
            ):
                requeue_model, requeue_debug = _choose_local_requeue_model(
                    backend_selector=backend_selector,
                    stream=True,
                    local_models=local_models,
                    cloud_model=cloud_model,
                )
                if requeue_model and requeue_model != cloud_model:
                    requeue_timeout = float(getattr(config, "local_requeue_timeout_after_cloud_failure", 300.0))
                    _diag(
                        "cloud_unavailable",
                        endpoint="/api/chat",
                        model=current_stream_model,
                        error=str(e),
                        prompt_tokens=int(prompt_tokens),
                        thinking_tokens=int(thinking_tokens),
                    )
                    _diag(
                        "local_requeue",
                        endpoint="/api/chat",
                        failed_model=current_stream_model,
                        retry_model=requeue_model,
                        reason="cloud_unavailable_requeue",
                        error=str(e),
                        wait_budget_seconds=requeue_timeout,
                        selected_active_connections=requeue_debug.get("selected_active"),
                        load_balancer=requeue_debug,
                    )
                    current_stream_model = requeue_model
                    context_limit = transport.model_num_ctx(current_stream_model)
                    requeued_after_cloud_failure = True
                    continue

            if requeued_after_cloud_failure and current_stream_model in local_models:
                _diag(
                    "stream_error",
                    endpoint="/api/chat",
                    model=current_stream_model,
                    error=str(e),
                    initial_error=initial_error,
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                )
                err_payload = {
                    "model": current_stream_model,
                    "created_at": created_at,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "error",
                    "error": str(e),
                }
                yield json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
                return

            forced_retry: Optional[Tuple[str, str]] = None
            if current_stream_model in local_models and not _is_timeout_error(e):
                err_s = str(e).lower()
                local_exhausted = len(local_prestart_failure_models) >= max(1, len(local_models))
                if "stream completed without assistant text" in err_s and local_exhausted:
                    forced_retry = (cloud_model, "empty_stream_local_exhausted")

            if forced_retry is not None:
                retry_model, retry_reason = forced_retry
            else:
                retry_model, retry_reason = _choose_retry_model(
                    backend_selector=backend_selector,
                    current_model=current_stream_model,
                    err=e,
                    stream=True,
                    local_models=local_models,
                    cloud_model=cloud_model,
                )

            if retry_model != current_stream_model:
                _diag(
                    "backend_retry",
                    endpoint="/api/chat",
                    failed_model=current_stream_model,
                    retry_model=retry_model,
                    reason=retry_reason,
                    error=str(e),
                )
                if retry_model == cloud_model:
                    _diag(
                        "cloud_fallback",
                        endpoint="/api/chat",
                        failed_model=current_stream_model,
                        retry_model=retry_model,
                        reason=retry_reason,
                        error=str(e),
                        wait_budget_seconds=float(getattr(config, "local_wait_timeout_before_cloud", 0.0)),
                    )
                current_stream_model = retry_model
                context_limit = transport.model_num_ctx(current_stream_model)
                continue

            _diag(
                "stream_error",
                endpoint="/api/chat",
                model=current_stream_model,
                error=str(e),
                initial_error=initial_error,
                prompt_tokens=int(prompt_tokens),
                thinking_tokens=int(thinking_tokens),
            )
            err_payload = {
                "model": current_stream_model,
                "created_at": created_at,
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "error",
                "error": str(e),
            }
            yield json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
            return


async def _handle_stream(
    *,
    transport: Any,
    config: Any,
    health_store: Any,
    backend_selector: Any,
    router_state: Any,
    model: str,
    messages: List[Dict[str, Any]],
    extra: Dict[str, Any],
    local_models: List[str],
    cloud_model: str,
    req_messages: Any,
    prompt_tokens: int,
    thinking_tokens: int,
    t_request_start: float,
    created_at: str,
    session_id: str,
    request_id: str,
    include_perf: bool,
    ctx_debug: Dict[str, Any],
    context_limit: int,
    _diag: Any,
) -> StreamingResponse:
    """Return a StreamingResponse that yields NDJSON chunks."""
    return StreamingResponse(
        _iter_ndjson_stream(
            transport=transport,
            config=config,
            health_store=health_store,
            backend_selector=backend_selector,
            router_state=router_state,
            model=model,
            messages=messages,
            extra=extra,
            local_models=local_models,
            cloud_model=cloud_model,
            prompt_tokens=prompt_tokens,
            thinking_tokens=thinking_tokens,
            t_request_start=t_request_start,
            created_at=created_at,
            include_perf=include_perf,
            ctx_debug=ctx_debug,
            context_limit=context_limit,
            _diag=_diag,
        ),
        media_type="application/x-ndjson",
    )


@router.post("/api/generate")
async def api_generate(req: OllamaGenerateRequest, request: FastAPIRequest):
    """Generate endpoint — converts to chat format and delegates to the chat handler."""
    messages = []
    if req.system:
        messages.append(OllamaMessage(role="system", content=req.system))
    messages.append(OllamaMessage(role="user", content=req.prompt))

    chat_req = OllamaChatRequest(
        model=req.model,
        messages=messages,
        stream=req.stream,
        options=req.options,
        keep_alive=req.keep_alive,
    )
    return await api_chat(chat_req, request)


# ---------------------------------------------------------------------------
# Session ID extraction
# ---------------------------------------------------------------------------

def _get_session_id(http_req: Any, req_options: Any) -> str:
    for h in ("x-session-id", "x-session_id", "x-openwebui-session", "x-conversation-id"):
        v = http_req.headers.get(h)
        if v:
            return v.strip()
    if isinstance(req_options, dict):
        v = req_options.get("session_id") or req_options.get("conversation_id")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return f"sess_{uuid.uuid4().hex}"


__all__ = [
    "router",
    "_extract_text_from_obj",
    "_merge_request_options",
    "_messages_to_token_text",
    "_get_session_id",
    "_now_created_at",
    "_sanitize_semverish",
    "build_perf_stats",
]
