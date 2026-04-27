#!/usr/bin/env python3
"""
Ollama Router (FastAPI) — quality-first model selection with:
- Deterministic pre-classifier for obvious code/devops/debug requests (skips LLM classifier when confident)
- LLM classifier with richer schema (domain + subdomain + task + strictness)
- New dedicated coding model: qwen3-coder:30b (routes ALL programming/coding/scripting by default)
- Token counting improvements:
  - Cheap character-based estimate always available (fast)
  - High-cost HF tokenization (accurate) only when estimate indicates you may be near context limits
  - Separate tokenization families for Qwen and GPT-OSS
- Silent inline truncation (existing) preserved
- Silent context overflow escalation (existing) preserved
"""

import json
import logging
import os
import time
import socket
import uuid
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from litellm import Router
from contextlib import asynccontextmanager

# ------------------------------------------------------
# Public / provider identity
# ------------------------------------------------------
# This is the public model name OpenWebUI will see via /api/tags and send back in /api/chat and /api/generate.
PUBLIC_MODEL_NAME = os.getenv("ROUTER_PUBLIC_MODEL_NAME", "Imbrulo_Equilibrato:latest")

# How long (seconds) we claim a model remains loaded for /api/ps expires_at.
PS_EXPIRES_AFTER_SECONDS = int(os.getenv("ROUTER_PS_EXPIRES_AFTER_SECONDS", "300"))

# Upstream Ollama server base URL (for /api/version passthrough)
UPSTREAM_OLLAMA_BASE_URL = os.getenv("UPSTREAM_OLLAMA_BASE_URL", "http://localhost:11434")
UPSTREAM_HTTP_TIMEOUT_SECONDS = float(os.getenv("UPSTREAM_HTTP_TIMEOUT_SECONDS", "2.0"))
OLLAMA_VERSION_FALLBACK = os.getenv("OLLAMA_VERSION_FALLBACK", "0.0.0")

# ------------------------------------------------------
# Host info
# ------------------------------------------------------
HOSTNAME = socket.gethostname()
PID = os.getpid()

# ------------------------------------------------------
# Logging setup (single-line logs)
# ------------------------------------------------------
LOG_LEVEL_NAME = os.getenv("ROUTER_LOG_LEVEL", "INFO").upper()
LOG_LEVEL = getattr(logging, LOG_LEVEL_NAME, logging.INFO)


class OneLineFormatter(logging.Formatter):
    """
    Force all log records onto a single line to keep JSON log collectors happy.
    """
    def format(self, record: logging.LogRecord) -> str:
        s = super().format(record)
        return s.replace("\n", " | ").replace("\r", " ").replace("\t", " ")


_handler = logging.StreamHandler()
_handler.setLevel(LOG_LEVEL)
_handler.setFormatter(OneLineFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
logging.basicConfig(level=LOG_LEVEL, handlers=[_handler], force=True)

logger = logging.getLogger("ollama-router")
lite_logger = logging.getLogger("LiteLLM")
lite_logger.setLevel(LOG_LEVEL)
lite_logger.handlers.clear()
lite_logger.addHandler(_handler)
lite_logger.propagate = False

logger.info(
    "Router started HOST=%s PID=%s LEVEL=%s PUBLIC_MODEL_NAME=%s UPSTREAM=%s",
    HOSTNAME,
    PID,
    LOG_LEVEL_NAME,
    PUBLIC_MODEL_NAME,
    UPSTREAM_OLLAMA_BASE_URL,
)

# ------------------------------------------------------
# Feature knobs
# ------------------------------------------------------
# Include x_router_perf in responses (handy for debugging tokens/sec etc.)
INCLUDE_X_ROUTER_PERF = os.getenv("ROUTER_INCLUDE_X_ROUTER_PERF", "1") == "1"

# If enabled, respect client-supplied internal model names (bypasses routing)
HONOR_CLIENT_MODEL = os.getenv("ROUTER_HONOR_CLIENT_MODEL", "0") == "1"

# Allow disabling Gemini trigger routing.
# IMPORTANT: "1" means enabled, "0" means disabled.
# (Your previous code inverted this logic.)
GEMINI_TRIGGER_ENABLED = os.getenv("ROUTER_GEMINI_TRIGGER_ENABLED", "1") == "1"

# ------------------------------------------------------
# Token counting knobs (quality first, efficiency second)
# ------------------------------------------------------
TOKEN_COUNT_HIGH_COST_ENABLED = os.getenv("ROUTER_TOKEN_COUNT_HIGH_COST_ENABLED", "1") == "1"

CHARS_PER_TOKEN_QWEN = float(os.getenv("ROUTER_CHARS_PER_TOKEN_QWEN", "3.6"))
CHARS_PER_TOKEN_GPTOSS = float(os.getenv("ROUTER_CHARS_PER_TOKEN_GPTOSS", "3.9"))

TOKEN_COUNT_HF_TRIGGER_PCT_CTX = float(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_PCT_CTX", "0.55"))
TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS = int(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS", "6000"))

HF_TOKENIZER_QWEN = os.getenv("ROUTER_HF_TOKENIZER_QWEN", "").strip()
HF_TOKENIZER_GPTOSS = os.getenv("ROUTER_HF_TOKENIZER_GPTOSS", "").strip()
HF_TOKENIZER_LOCAL_ONLY = os.getenv("ROUTER_HF_TOKENIZER_LOCAL_ONLY", "1") == "1"

# ------------------------------------------------------
# Context overflow routing knobs
# ------------------------------------------------------
CONTEXT_OVERFLOW_HEADROOM_PCT = float(os.getenv("ROUTER_CTX_OVERFLOW_HEADROOM_PCT", "0.35"))
DEFAULT_MODEL_CTX = int(os.getenv("ROUTER_DEFAULT_MODEL_CTX", "8192"))

# ------------------------------------------------------
# Context truncation knobs (silent, inline)
# ------------------------------------------------------
TRUNCATE_ENABLED = os.getenv("ROUTER_TRUNCATE_ENABLED", "1") == "1"
TRUNCATE_TARGET_CTX = int(os.getenv("ROUTER_TRUNCATE_TARGET_CTX", "0"))
TRUNCATE_MARGIN_TOKENS = int(os.getenv("ROUTER_TRUNCATE_MARGIN_TOKENS", "2000"))
TRUNCATE_TAIL_TOKENS = int(os.getenv("ROUTER_TRUNCATE_TAIL_TOKENS", "18000"))
TRUNCATE_USE_SUMMARY = os.getenv("ROUTER_TRUNCATE_USE_SUMMARY", "1") == "1"
TRUNCATE_SUMMARY_TOKENS = int(os.getenv("ROUTER_TRUNCATE_SUMMARY_TOKENS", "1200"))

TRUNCATE_CLIP_HEAD_CHARS = int(os.getenv("ROUTER_TRUNCATE_CLIP_HEAD_CHARS", "12000"))
TRUNCATE_CLIP_TAIL_CHARS = int(os.getenv("ROUTER_TRUNCATE_CLIP_TAIL_CHARS", "12000"))
TRUNCATE_CLIP_MARKER = os.getenv("ROUTER_TRUNCATE_CLIP_MARKER", "\n...[truncated for context limit]...\n")

# ------------------------------------------------------
# HF Tokenizer implementation (optional, gated)
# ------------------------------------------------------
_hf_tok_qwen = None
_hf_tok_gptoss = None


def _load_hf_tokenizer(model_id: str):
    """
    Load an HF tokenizer. This is considered "high-cost" because:
    - It can be CPU-heavy
    - It can allocate memory
    - It can hit disk/cache
    """
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
            local_files_only=HF_TOKENIZER_LOCAL_ONLY,
        )
    except Exception as e:
        logger.warning(
            "HF tokenizer load failed model_id=%s local_only=%s err=%s",
            model_id,
            HF_TOKENIZER_LOCAL_ONLY,
            str(e),
        )
        return None


def _ensure_hf_tokenizers():
    """
    Lazy-load tokenizers only if we might use them.
    """
    global _hf_tok_qwen, _hf_tok_gptoss

    if TOKEN_COUNT_HIGH_COST_ENABLED and _hf_tok_qwen is None and HF_TOKENIZER_QWEN:
        _hf_tok_qwen = _load_hf_tokenizer(HF_TOKENIZER_QWEN)
        if _hf_tok_qwen is not None:
            logger.info("HF tokenizer enabled family=qwen model_id=%s", HF_TOKENIZER_QWEN)

    if TOKEN_COUNT_HIGH_COST_ENABLED and _hf_tok_gptoss is None and HF_TOKENIZER_GPTOSS:
        _hf_tok_gptoss = _load_hf_tokenizer(HF_TOKENIZER_GPTOSS)
        if _hf_tok_gptoss is not None:
            logger.info("HF tokenizer enabled family=gptoss model_id=%s", HF_TOKENIZER_GPTOSS)


def _cheap_token_estimate(text: str, *, family: str) -> int:
    if not text:
        return 1
    cpt = CHARS_PER_TOKEN_QWEN if family == "qwen" else CHARS_PER_TOKEN_GPTOSS
    return max(1, int((len(text) / max(1e-6, cpt)) + 0.999))


def _hf_count_tokens(text: str, *, family: str) -> Optional[int]:
    if not TOKEN_COUNT_HIGH_COST_ENABLED:
        return None

    _ensure_hf_tokenizers()

    tok = _hf_tok_qwen if family == "qwen" else _hf_tok_gptoss
    if tok is None:
        return None

    try:
        return max(1, len(tok.encode(text)))
    except Exception:
        return None


def count_tokens_smart(text: str, *, family: str, ctx_hint: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    est = _cheap_token_estimate(text, family=family)
    debug: Dict[str, Any] = {
        "family": family,
        "used_high_cost": False,
        "est_tokens": int(est),
        "final_tokens": int(est),
        "trigger_reason": "none",
    }

    if not TOKEN_COUNT_HIGH_COST_ENABLED:
        return est, debug

    trigger_by_min = est >= TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS
    trigger_by_ctx = False
    if ctx_hint and ctx_hint > 0:
        trigger_by_ctx = est >= int(ctx_hint * TOKEN_COUNT_HF_TRIGGER_PCT_CTX)

    if not (trigger_by_min or trigger_by_ctx):
        debug["trigger_reason"] = "below_threshold"
        return est, debug

    debug["trigger_reason"] = "min_tokens" if trigger_by_min else "pct_ctx"

    exact = _hf_count_tokens(text, family=family)
    if exact is None:
        debug["trigger_reason"] = debug["trigger_reason"] + "|hf_unavailable"
        return est, debug

    debug["used_high_cost"] = True
    debug["final_tokens"] = int(exact)
    return int(exact), debug


def _family_for_internal_model(model_name: str) -> str:
    if "gpt-oss" in (model_name or ""):
        return "gptoss"
    return "qwen"


# ------------------------------------------------------
# Global State (must exist before lifespan/app startup)
# ------------------------------------------------------
ACTIVE_MODELS: Dict[str, Dict[str, Any]] = {}

# ------------------------------------------------------
# FastAPI
# ------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)

# ------------------------------------------------------
# Diagnostics (JSON lines file + structured log line)
# ------------------------------------------------------
DIAG_LOG_DIR = os.getenv("ROUTER_DIAG_LOG_DIR", "/var/log/imbrulo")
DIAG_LOG_FILE = os.getenv("ROUTER_DIAG_LOG_FILE", "router.json")


def emit_diag(event: str, **data):
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": HOSTNAME,
        "pid": PID,
        "event": event,
        **data,
    }
    diag_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    logger.info("DIAG %s", diag_json)

    try:
        os.makedirs(DIAG_LOG_DIR, exist_ok=True)
        with open(os.path.join(DIAG_LOG_DIR, DIAG_LOG_FILE), "a", encoding="utf-8") as f:
            f.write(diag_json + "\n")
    except Exception:
        pass


# ------------------------------------------------------
# Model list (internal)
# ------------------------------------------------------
MODEL_LIST = [
    {
        "model_name": "local-qwen3-4b-instruct",
        "expense_rank": 10,
        "litellm_params": {
            "model": "ollama/qwen3:4b-instruct-2507-q4_K_M",
            "api_base": "http://localhost:11434",
            "extra_body": {
                "options": {
                    "num_ctx": 4000,
                    "repeat_penalty": 1.15,
                    "repeat_last_n": 128,
                    "temperature": 0.7,
                    "num_predict": 1500,
                }
            },
        },
    },
    {
        "model_name": "local-qwen3-14b",
        "expense_rank": 30,
        "litellm_params": {
            "model": "ollama/qwen3:14b-q4_K_M",
            "api_base": "http://localhost:11434",
            "extra_body": {"options": {"num_ctx": 32000}},
        },
    },
    {
        "model_name": "local-qwen3-30b-instruct",
        "expense_rank": 60,
        "litellm_params": {
            "model": "ollama/qwen3:30b-a3b-instruct-2507-q4_K_M",
            "api_base": "http://localhost:11434",
            "extra_body": {"options": {"num_ctx": 64000}},
        },
    },
    {
        "model_name": "local-qwen3-coder-30b",
        "expense_rank": 65,
        "litellm_params": {
            "model": "ollama/qwen3-coder:30b",
            "api_base": "http://localhost:11434",
            "extra_body": {"options": {"num_ctx": 64000}},
        },
    },
    {
        "model_name": "local-gpt-oss-20b",
        "expense_rank": 80,
        "litellm_params": {
            "model": "ollama/gpt-oss:20b",
            "api_base": "http://localhost:11434",
            "extra_body": {"options": {"num_ctx": 64000}},
        },
    },
    {
        "model_name": "gemini-2.5-flash",
        "expense_rank": 50,
        "litellm_params": {"model": "gemini/gemini-2.5-flash"},
    },
]


def _model_num_ctx(cfg: dict) -> int:
    try:
        return int(
            cfg.get("litellm_params", {})
            .get("extra_body", {})
            .get("options", {})
            .get("num_ctx", DEFAULT_MODEL_CTX)
        )
    except Exception:
        return DEFAULT_MODEL_CTX


MODEL_CTX: Dict[str, int] = {cfg["model_name"]: _model_num_ctx(cfg) for cfg in MODEL_LIST}
MODEL_EXPENSE: Dict[str, int] = {cfg["model_name"]: int(cfg.get("expense_rank", 0)) for cfg in MODEL_LIST}
INTERNAL_MODEL_NAMES = set(MODEL_CTX.keys())
PUBLIC_CONTEXT_LENGTH = max(MODEL_CTX.values()) if MODEL_CTX else DEFAULT_MODEL_CTX

if TRUNCATE_TARGET_CTX <= 0:
    TRUNCATE_TARGET_CTX = PUBLIC_CONTEXT_LENGTH

router = Router(
    model_list=MODEL_LIST,
    set_verbose=LOG_LEVEL <= logging.DEBUG,
    debug_level="DEBUG" if LOG_LEVEL <= logging.DEBUG else "INFO",
)

# ------------------------------------------------------
# /api/ps bookkeeping
# ------------------------------------------------------
def _ps_touch(model_name: str):
    now = time.time()
    rec = ACTIVE_MODELS.get(model_name)
    if not rec:
        ACTIVE_MODELS[model_name] = {
            "active": 0,
            "last_used": now,
            "context_length": int(MODEL_CTX.get(model_name, DEFAULT_MODEL_CTX)),
        }
    else:
        rec["last_used"] = now


def _ps_inc(model_name: str):
    _ps_touch(model_name)
    ACTIVE_MODELS[model_name]["active"] += 1


def _ps_dec(model_name: str):
    rec = ACTIVE_MODELS.get(model_name)
    if not rec:
        return
    rec["active"] = max(0, int(rec.get("active", 0)) - 1)
    rec["last_used"] = time.time()


def _rfc3339(dt: datetime) -> str:
    return dt.isoformat()


# ------------------------------------------------------
# Ollama API schemas
# ------------------------------------------------------
class OllamaMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OllamaChatRequest(BaseModel):
    model: str
    messages: List[OllamaMessage]
    stream: Optional[bool] = True
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[str] = Field(default=None, alias="keep_alive")


class OllamaGenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = True
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[str] = Field(default=None, alias="keep_alive")


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
def now_created_at() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _messages_to_token_text(messages: List[OllamaMessage]) -> str:
    return "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages)


def normalize_classifier_output(data: dict) -> dict:
    defaults = {
        "difficulty": "normal",
        "domain": "general",
        "subdomain": "other",
        "task": "explain",
        "length_class": "medium",
        "requires_long_context": False,
        "requires_high_quality": False,
        "needs_strictness": False,
    }
    if not isinstance(data, dict):
        return defaults
    for k, v in defaults.items():
        if k not in data:
            data[k] = v
    return data


def aggregate_text_for_classification(messages: List[OllamaMessage]) -> str:
    return "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages if m.role in ("system", "user"))


def has_gemini_trigger(messages: List[OllamaMessage]) -> bool:
    trigger = "large context non-confidential"
    return any(trigger in (m.content or "").lower() for m in messages)


def build_perf_stats_ollama(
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

    perf.update(
        {
            "total_duration": int(total_duration_ns),
            "load_duration": 0,
            "prompt_eval_count": int(prompt_tokens),
            "prompt_eval_duration": int(prompt_eval_duration_ns),
            "eval_count": int(completion_tokens),
            "eval_duration": int(eval_duration_ns),
        }
    )
    return perf


# ------------------------------------------------------
# Silent context truncation (inline)
# ------------------------------------------------------
def _clip_content(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if TRUNCATE_CLIP_HEAD_CHARS <= 0 or TRUNCATE_CLIP_TAIL_CHARS <= 0:
        return text
    if len(text) <= (TRUNCATE_CLIP_HEAD_CHARS + TRUNCATE_CLIP_TAIL_CHARS + len(TRUNCATE_CLIP_MARKER)):
        return text
    head = text[:TRUNCATE_CLIP_HEAD_CHARS]
    tail = text[-TRUNCATE_CLIP_TAIL_CHARS:]
    return head + TRUNCATE_CLIP_MARKER + tail


def _msg_tokens_est(m: OllamaMessage) -> int:
    t, _dbg = count_tokens_smart(f"{m.role.upper()}: {m.content}", family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)
    return t + 2


def summarize_dropped_history(
    dropped: List[OllamaMessage],
    *,
    summary_tokens: int,
    session_id: str,
    request_id: str,
) -> str:
    src = _messages_to_token_text(dropped)
    if len(src) > 40000:
        src = src[:20000] + "\n...[clipped input for summarization]...\n" + src[-20000:]

    prompts = [
        {
            "role": "system",
            "content": (
                "Summarize the prior conversation for continuity.\n"
                "Keep concrete requirements, decisions, constraints, errors, configs, and TODOs.\n"
                "Be concise and factual. No extra commentary."
            ),
        },
        {"role": "user", "content": src},
    ]
    try:
        resp = router.completion(
            model="local-qwen3-4b-instruct",
            messages=prompts,
            temperature=0,
            max_tokens=max(128, min(2000, int(summary_tokens))),
        )
        out = ""
        try:
            out = resp.choices[0].message["content"]
        except Exception:
            out = ""
        return (out or "").strip()
    except Exception as e:
        emit_diag("trunc_summary_error", session_id=session_id, request_id=request_id, error=str(e))
        return "Summary unavailable (summarization error)."


def truncate_messages_inline(
    messages: List[OllamaMessage],
    *,
    budget_tokens: int,
    tail_tokens: int,
    use_summary: bool,
    summary_tokens: int,
    session_id: str,
    request_id: str,
) -> Tuple[List[OllamaMessage], Dict[str, Any]]:
    system_msgs: List[OllamaMessage] = [m for m in messages if m.role == "system"]
    non_system: List[OllamaMessage] = [m for m in messages if m.role != "system"]

    tail: List[OllamaMessage] = []
    tail_tok = 0
    for m in reversed(non_system):
        t = _msg_tokens_est(m)
        if not tail and t > tail_tokens:
            m = OllamaMessage(role=m.role, content=_clip_content(m.content))
            t = _msg_tokens_est(m)
        if tail and (tail_tok + t) > tail_tokens:
            break
        tail.insert(0, m)
        tail_tok += t

    sys_tok = sum(_msg_tokens_est(m) for m in system_msgs)
    base_tok_est = sys_tok + tail_tok

    if base_tok_est <= budget_tokens:
        out = system_msgs + tail
        out_text = _messages_to_token_text(out)
        out_tok, _ = count_tokens_smart(out_text, family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)
        return out, {
            "truncated": False,
            "budget_tokens": int(budget_tokens),
            "raw_messages": int(len(messages)),
            "final_messages": int(len(out)),
            "raw_tokens_est": int(base_tok_est),
            "final_tokens": int(out_tok),
        }

    kept_system: List[OllamaMessage] = system_msgs[-1:] if system_msgs else []
    sys_tok = sum(_msg_tokens_est(m) for m in kept_system)
    base_tok_est = sys_tok + tail_tok

    dropped_from_tail = 0
    while tail and base_tok_est > budget_tokens:
        drop_m = tail.pop(0)
        tail_tok = max(0, tail_tok - _msg_tokens_est(drop_m))
        dropped_from_tail += 1
        base_tok_est = sys_tok + tail_tok

    tail_len = len(tail)
    dropped_history = non_system[: max(0, len(non_system) - tail_len)]

    summary_msg: Optional[OllamaMessage] = None
    used_summary = False
    if use_summary and dropped_history:
        summary_text = summarize_dropped_history(
            dropped_history,
            summary_tokens=summary_tokens,
            session_id=session_id,
            request_id=request_id,
        )
        if summary_text:
            summary_msg = OllamaMessage(
                role="system",
                content=f"Conversation summary (auto-generated due to context limit):\n{summary_text}",
            )
            used_summary = True

    out: List[OllamaMessage] = kept_system + ([summary_msg] if summary_msg else []) + tail

    out_text = _messages_to_token_text(out)
    out_tok, _ = count_tokens_smart(out_text, family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)

    if used_summary and out_tok > budget_tokens:
        out = kept_system + tail
        used_summary = False
        out_text = _messages_to_token_text(out)
        out_tok, _ = count_tokens_smart(out_text, family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)

    clipped_messages = 0
    while out and out_tok > budget_tokens:
        idx = 0
        for i, m in enumerate(out):
            if m.role != "system":
                idx = i
                break
        m = out[idx]
        new_m = OllamaMessage(role=m.role, content=_clip_content(m.content))
        out[idx] = new_m
        clipped_messages += 1

        out_text = _messages_to_token_text(out)
        new_tok, _ = count_tokens_smart(out_text, family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)

        if new_tok >= out_tok:
            out.pop(idx)
            out_text = _messages_to_token_text(out)
            new_tok, _ = count_tokens_smart(out_text, family="qwen", ctx_hint=TRUNCATE_TARGET_CTX)

        out_tok = new_tok

    return out, {
        "truncated": True,
        "budget_tokens": int(budget_tokens),
        "raw_messages": int(len(messages)),
        "final_messages": int(len(out)),
        "kept_system_messages": int(len(kept_system)),
        "used_summary": bool(used_summary),
        "dropped_history_messages": int(len(dropped_history)),
        "dropped_from_tail": int(dropped_from_tail),
        "clipped_messages": int(clipped_messages),
        "final_tokens": int(out_tok),
    }


# ------------------------------------------------------
# Context overflow routing (silent auto-escalation)
# ------------------------------------------------------
def _maybe_escalate_for_context(chosen: str, prompt_tokens: int) -> Tuple[str, Dict[str, Any]]:
    chosen_ctx = int(MODEL_CTX.get(chosen, DEFAULT_MODEL_CTX))
    threshold = int(chosen_ctx * (1.0 - CONTEXT_OVERFLOW_HEADROOM_PCT))
    info: Dict[str, Any] = {
        "prompt_tokens": int(prompt_tokens),
        "chosen": chosen,
        "chosen_ctx": int(chosen_ctx),
        "threshold": int(threshold),
        "headroom_pct": CONTEXT_OVERFLOW_HEADROOM_PCT,
        "escalated": False,
        "final": chosen,
        "final_ctx": int(chosen_ctx),
        "final_expense": int(MODEL_EXPENSE.get(chosen, 0)),
        "candidates": [],
    }

    if prompt_tokens <= threshold:
        return chosen, info

    chosen_expense = int(MODEL_EXPENSE.get(chosen, 0))
    eligible: List[Tuple[int, str, int]] = []
    for cfg in MODEL_LIST:
        name = cfg["model_name"]
        exp = int(cfg.get("expense_rank", 0))
        ctx = int(MODEL_CTX.get(name, DEFAULT_MODEL_CTX))
        if exp >= chosen_expense and ctx >= int(prompt_tokens * 1.02):
            eligible.append((exp, name, ctx))

    eligible.sort(key=lambda t: t[0])
    info["candidates"] = [{"model": n, "expense": int(e), "ctx": int(c)} for (e, n, c) in eligible[:8]]

    if eligible:
        exp, name, ctx = eligible[0]
        info.update(
            {
                "escalated": True,
                "final": name,
                "final_ctx": int(ctx),
                "final_expense": int(exp),
                "reason": "prompt_tokens_exceed_threshold",
            }
        )
        return name, info

    info.update({"escalated": False, "overflow": True, "reason": "no_eligible_model"})
    return chosen, info


# ------------------------------------------------------
# Deterministic pre-classifier (fast, higher precision for code)
# ------------------------------------------------------
# High/medium confidence signals + legal negative-prior to avoid misrouting contracts.
_CODE_KEYWORDS = re.compile(
    r"\b(def|class|import|from|return|async|await|lambda|function|var|let|const|"
    r"select|insert|update|delete|create\s+table|alter\s+table|drop\s+table)\b",
    re.IGNORECASE,
)

_STACKTRACE_PATTERNS = [
    re.compile(r"Traceback \(most recent call last\)", re.IGNORECASE),
    re.compile(r"\b(File \".+\", line \d+)", re.IGNORECASE),
    re.compile(r"\b(SyntaxError|TypeError|ValueError|KeyError|IndexError|Exception)\b"),
    re.compile(r"\b(segmentation fault|core dumped)\b", re.IGNORECASE),
]

_DIFF_PATTERN = re.compile(r"(?m)^(diff --git|@@\s+-\d+,\d+)", re.IGNORECASE)

# IMPORTANT: this must NOT match Markdown headings. Require prompt + a real command word.
_CLI_PROMPT_PATTERN = re.compile(
    r"(?m)^(?:\$|#)\s+(sudo|apt|apt-get|dnf|yum|pacman|docker|kubectl|systemctl|git|"
    r"python|python3|pip|pip3|terraform|helm|ansible|curl|wget|jq|sed|awk|grep|journalctl|iptables|ufw)\b"
)

_LEGAL_MARKERS = re.compile(
    r"\b("
    r"agreement|whereas|hereinafter|party|parties|governing law|jurisdiction|"
    r"indemnif|limitation of liability|warranty|confidential|non[- ]disclosure|"
    r"force majeure|termination|arbitration|assign(?:ment)?|severability|"
    r"hold harmless|damages|breach|notice\s+(?:to|of)|effective date"
    r")\b",
    re.IGNORECASE,
)

_FILE_EXTENSIONS = [
    ".py", ".js", ".ts", ".go", ".rs", ".java", ".cs", ".cpp", ".c",
    ".sql", ".sh", ".ps1", ".tf", ".yaml", ".yml", ".json", ".toml",
]


def preclassify(messages: List[OllamaMessage]) -> Optional[dict]:
    """
    Attempt to classify without calling an LLM.

    Behavior:
    - Immediate code classification for very high-confidence signals (diff, stacktrace).
    - For medium-confidence signals (fences, intent words, file extensions, CLI blocks),
      require corroboration and apply a legal negative-prior.
    """
    text = aggregate_text_for_classification(messages)
    if not text:
        return None

    t = text.lower()

    # High-confidence code signals
    has_stacktrace = any(p.search(text) for p in _STACKTRACE_PATTERNS)
    has_diff = _DIFF_PATTERN.search(text) is not None

    if has_stacktrace or has_diff:
        length_class = "long" if len(text) > 24000 else ("medium" if len(text) > 4000 else "short")
        return {
            "difficulty": "normal",
            "domain": "code",
            "subdomain": "other",
            "task": "debug" if has_stacktrace else "review",
            "length_class": length_class,
            "requires_long_context": len(text) > 24000,
            "requires_high_quality": False,
            "needs_strictness": True,
        }

    # Medium-confidence signals
    has_fence = "```" in text
    has_cli = _CLI_PROMPT_PATTERN.search(text) is not None
    has_file_ext = any(ext in t for ext in _FILE_EXTENSIONS)
    has_code_tokens = _CODE_KEYWORDS.search(text) is not None

    # Narrow intent words to avoid legal “fix this clause” false positives.
    # Keep “debug/refactor/compile/runtime error” but drop generic “review/fix this”.
    intent_kw = any(
        k in t for k in [
            "debug", "refactor", "stack trace", "compile", "compiler error",
            "runtime error", "segfault", "traceback", "exception",
            "unit test", "pytest", "npm test", "go test",
        ]
    )

    # Legal negative prior
    has_legal_markers = _LEGAL_MARKERS.search(text) is not None

    # Cheap deterministic scoring
    # (CLI + file extension are stronger; fence is weak; keywords add mild support.)
    score = 0
    score += 2 if has_cli else 0
    score += 2 if has_file_ext else 0
    score += 1 if has_fence else 0
    score += 1 if has_code_tokens else 0
    score += 1 if intent_kw else 0

    # Penalize likely legal text unless very strong code evidence exists.
    if has_legal_markers:
        score -= 3

    # Corroboration gate:
    # - Score >= 3 means at least two medium signals, or one strong + one medium.
    # - This avoids “``` + legal text” and “# heading” misfires.
    if score < 3:
        return None

    # Subdomain inference
    if ".py" in t or "python" in t:
        subdomain = "python"
    elif ".sql" in t or "select " in t:
        subdomain = "sql"
    elif any(x in t for x in [".js", ".ts", "node", "npm ", "yarn "]):
        subdomain = "js"
    elif has_cli or any(x in t for x in ["docker", "kubernetes", "kubectl", "terraform", "helm", "systemctl"]):
        subdomain = "devops"
    elif any(x in t for x in ["pfsense", "iptables", "bgp", "dns", "dhcp", "tcpdump", "wireshark"]):
        subdomain = "networking"
    else:
        subdomain = "other"

    # Task inference
    if any(k in t for k in ["refactor", "rewrite", "cleanup"]):
        task = "refactor"
    elif any(k in t for k in ["review", "code review"]):
        task = "review"
    elif intent_kw:
        task = "debug"
    elif any(k in t for k in ["plan", "design", "architecture"]):
        task = "plan"
    else:
        task = "write"

    needs_strictness = any(
        k in t for k in [
            "final runnable", "must compile", "no placeholders",
            "production-ready", "exact output", "strict",
        ]
    )

    if len(text) > 24000:
        length_class = "long"
        requires_long_context = True
    elif len(text) > 4000:
        length_class = "medium"
        requires_long_context = False
    else:
        length_class = "short"
        requires_long_context = False

    return {
        "difficulty": "normal",
        "domain": "code",
        "subdomain": subdomain,
        "task": task,
        "length_class": length_class,
        "requires_long_context": requires_long_context,
        "requires_high_quality": False,
        "needs_strictness": needs_strictness,
    }


# ------------------------------------------------------
# LLM Classifier / Routing
# ------------------------------------------------------
def classify_prompt(messages: List[OllamaMessage], *, session_id: str, request_id: str) -> Tuple[dict, int]:
    start = time.perf_counter()
    text = aggregate_text_for_classification(messages)

    system_prompt = (
        "You are a routing classifier for an LLM system.\n"
        "You will see system and user messages.\n"
        "Respond ONLY with a valid JSON object, no backticks, no extra text.\n\n"
        "Schema:\n"
        "{\n"
        '  "difficulty": "trivial" | "normal" | "complex",\n'
        '  "domain": "general" | "code" | "math" | "legal" | "other",\n'
        '  "subdomain": "python" | "js" | "sql" | "devops" | "networking" | "other",\n'
        '  "task": "write" | "debug" | "review" | "refactor" | "explain" | "plan",\n'
        '  "length_class": "short" | "medium" | "long",\n'
        '  "requires_long_context": true | false,\n'
        '  "requires_high_quality": true | false,\n'
        '  "needs_strictness": true | false\n'
        "}\n\n"
        "Guidance:\n"
        '- Use "code" for programming, debugging, refactoring, scripts, configs, CLI output.\n'
        '- Use "math" for proofs, derivations, formal reasoning.\n'
        '- Use "legal" for contracts, statutes, compliance, legal drafting.\n'
        '- Use needs_strictness=true when user wants runnable/compilable code, exact formatting, or zero placeholders.\n'
        '- Use requires_high_quality=true for careful reasoning, complex debugging, architecture tradeoffs.\n'
        '- Use requires_long_context=true if the user provides or references large docs/logs/many pages.\n'
        "Respond ONLY with JSON exactly matching the schema."
    )

    prompts = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]

    logger.debug(
        "classifier_prompt session_id=%s request_id=%s system=%s user=%s",
        session_id,
        request_id,
        system_prompt,
        text,
    )

    cls_prompt_tokens, cls_prompt_dbg = count_tokens_smart(
        system_prompt + "\n" + text,
        family="qwen",
        ctx_hint=32000,
    )

    try:
        resp = router.completion(
            model="local-qwen3-4b-instruct",
            messages=prompts,
            temperature=0,
            max_tokens=250,
        )
        raw = resp.choices[0].message["content"]
        parsed = json.loads(raw)
        cls_completion_tokens, cls_comp_dbg = count_tokens_smart(raw, family="qwen", ctx_hint=32000)
    except Exception as e:
        emit_diag(
            "classifier_error",
            session_id=session_id,
            request_id=request_id,
            error=str(e),
        )
        parsed = {}
        raw = ""
        cls_completion_tokens = 0
        cls_comp_dbg = {"used_high_cost": False, "est_tokens": 0, "final_tokens": 0, "trigger_reason": "error"}

    thinking_tokens = int(cls_prompt_tokens + cls_completion_tokens)
    result = normalize_classifier_output(parsed)

    logger.info(
        "classifier_output session_id=%s request_id=%s output=%s",
        session_id,
        request_id,
        json.dumps(result, separators=(",", ":"), ensure_ascii=False),
    )

    emit_diag(
        "classifier",
        session_id=session_id,
        request_id=request_id,
        duration=time.perf_counter() - start,
        output=result,
        prompt_tokens=int(cls_prompt_tokens),
        completion_tokens=int(cls_completion_tokens),
        thinking_tokens=int(thinking_tokens),
        raw=raw,
        token_debug={"prompt": cls_prompt_dbg, "completion": cls_comp_dbg},
    )
    return result, thinking_tokens


def choose_model(messages: List[OllamaMessage], *, session_id: str, request_id: str) -> Tuple[str, int, dict]:
    t0 = time.perf_counter()

    if GEMINI_TRIGGER_ENABLED and has_gemini_trigger(messages):
        emit_diag(
            "routing",
            session_id=session_id,
            request_id=request_id,
            chosen="gemini-2.5-flash",
            reason="gemini_trigger",
            duration=time.perf_counter() - t0,
        )
        return "gemini-2.5-flash", 0, {"domain": "general", "reason": "gemini_trigger"}

    pre = preclassify(messages)
    if pre is not None:
        cls = normalize_classifier_output(pre)
        thinking_tokens = 0
        emit_diag(
            "routing_classifier_skipped",
            session_id=session_id,
            request_id=request_id,
            reason="preclassify_confident",
            classifier=cls,
        )
    else:
        cls, thinking_tokens = classify_prompt(messages, session_id=session_id, request_id=request_id)

    difficulty = cls["difficulty"]
    domain = cls["domain"]
    length_class = cls["length_class"]
    requires_long_context = bool(cls["requires_long_context"])
    requires_high_quality = bool(cls["requires_high_quality"])
    needs_strictness = bool(cls["needs_strictness"])

    if domain == "code":
        if difficulty == "complex" or requires_high_quality:
            chosen = "local-gpt-oss-20b"
        else:
            chosen = "local-qwen3-coder-30b"

    elif domain == "math":
        if difficulty != "trivial" or requires_high_quality or needs_strictness:
            chosen = "local-gpt-oss-20b"
        else:
            chosen = "local-qwen3-14b"

    elif domain == "legal":
        if requires_long_context or length_class == "long":
            chosen = "local-qwen3-30b-instruct"
        elif difficulty == "complex" or requires_high_quality or needs_strictness:
            chosen = "local-qwen3-14b"
        else:
            chosen = "local-qwen3-4b-instruct"

    else:
        if length_class == "short" and difficulty == "trivial":
            chosen = "local-qwen3-4b-instruct"
        elif length_class in ("short", "medium") and difficulty in ("trivial", "normal") and not requires_high_quality:
            chosen = "local-qwen3-4b-instruct"
        elif requires_long_context or length_class == "long":
            chosen = "local-qwen3-30b-instruct"
        elif difficulty == "complex" or requires_high_quality or needs_strictness:
            chosen = "local-qwen3-14b"
        else:
            chosen = "local-qwen3-4b-instruct"

    emit_diag(
        "routing",
        session_id=session_id,
        request_id=request_id,
        chosen=chosen,
        classifier=cls,
        thinking_tokens=int(thinking_tokens),
        duration=time.perf_counter() - t0,
    )
    return chosen, thinking_tokens, cls


def _normalize_requested_model(requested: str) -> str:
    if requested == PUBLIC_MODEL_NAME:
        return "__router__"
    return requested


def _sanitize_semverish(version: str) -> str:
    if not isinstance(version, str):
        return OLLAMA_VERSION_FALLBACK
    v = version.strip()
    if not v:
        return OLLAMA_VERSION_FALLBACK
    if v.startswith("v") and len(v) > 1 and v[1].isdigit():
        v = v[1:]
    if not v[0].isdigit():
        return OLLAMA_VERSION_FALLBACK
    return v


def _get_upstream_version() -> str:
    url = f"{UPSTREAM_OLLAMA_BASE_URL.rstrip('/')}/api/version"
    req = Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=UPSTREAM_HTTP_TIMEOUT_SECONDS) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            v = data.get("version")
            if isinstance(v, str) and v.strip():
                return _sanitize_semverish(v)
    except (HTTPError, URLError, TimeoutError, ValueError) as e:
        emit_diag("upstream_version_error", url=url, error=str(e))
    except Exception as e:
        emit_diag("upstream_version_error", url=url, error=str(e))
    return _sanitize_semverish(OLLAMA_VERSION_FALLBACK)


def _get_session_id(http_req: FastAPIRequest, req_options: Optional[Dict[str, Any]]) -> str:
    for h in ("x-session-id", "x-session_id", "x-openwebui-session", "x-conversation-id"):
        v = http_req.headers.get(h)
        if v:
            return v.strip()
    if req_options:
        v = req_options.get("session_id") or req_options.get("conversation_id")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return f"sess_{uuid.uuid4().hex}"


# ------------------------------------------------------
# Ollama provider endpoints
# ------------------------------------------------------
@app.get("/")
async def root():
    return JSONResponse(content={"ok": True, "service": "ollama-router"})


@app.get("/api/version")
async def api_version():
    version = _get_upstream_version()
    return JSONResponse(content={"version": version})


@app.get("/api/tags")
async def api_tags():
    model_obj = {
        "name": PUBLIC_MODEL_NAME,
        "model": PUBLIC_MODEL_NAME,
        "modified_at": now_created_at(),
        "size": 0,
        "digest": "",
        "details": {
            "format": "gguf",
            "family": "router",
            "families": ["router"],
            "parameter_size": "",
            "quantization_level": "",
        },
    }
    return JSONResponse(content={"models": [model_obj]})


@app.get("/api/ps")
async def api_ps():
    now = time.time()
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=PS_EXPIRES_AFTER_SECONDS)
    models: List[Dict[str, Any]] = []

    for model_name, rec in list(ACTIVE_MODELS.items()):
        active = int(rec.get("active", 0))
        last_used = float(rec.get("last_used", 0.0))
        if active == 0 and (now - last_used) > PS_EXPIRES_AFTER_SECONDS:
            continue
        ctx_len = int(rec.get("context_length", int(MODEL_CTX.get(model_name, DEFAULT_MODEL_CTX))))
        models.append(
            {
                "model": model_name,
                "size": 0,
                "digest": "",
                "details": {
                    "family": "router",
                    "families": ["router"],
                    "parameter_size": "",
                    "quantization_level": "",
                },
                "expires_at": _rfc3339(expires_at),
                "size_vram": 0,
                "context_length": ctx_len,
            }
        )
    return JSONResponse(content={"models": models})


# ------------------------------------------------------
# Main Chat Endpoint
# ------------------------------------------------------
@app.post("/api/chat")
async def api_chat(req: OllamaChatRequest, http_req: FastAPIRequest):
    t_request_start = time.perf_counter()
    created_at = now_created_at()

    request_id = f"req_{uuid.uuid4().hex}"
    session_id = _get_session_id(http_req, req.options)

    requested_raw = req.model
    requested = _normalize_requested_model(requested_raw)

    thinking_tokens = 0
    model = "local-qwen3-4b-instruct"
    chosen = model
    context_limit = int(MODEL_CTX.get(model, DEFAULT_MODEL_CTX))
    classifier_used: dict = {}

    try:
        raw_token_text = _messages_to_token_text(req.messages)
        raw_prompt_tokens, raw_tok_dbg = count_tokens_smart(
            raw_token_text,
            family="qwen",
            ctx_hint=PUBLIC_CONTEXT_LENGTH,
        )

        emit_diag(
            "request_start",
            session_id=session_id,
            request_id=request_id,
            endpoint="/api/chat",
            stream=req.stream,
            client_model=requested_raw,
            normalized_model=requested,
            num_messages=len(req.messages),
            prompt_chars=len(raw_token_text),
            prompt_tokens=int(raw_prompt_tokens),
            token_debug={"raw": raw_tok_dbg},
            truncation_enabled=TRUNCATE_ENABLED,
            trunc_target_ctx=int(TRUNCATE_TARGET_CTX),
            gemini_trigger_enabled=GEMINI_TRIGGER_ENABLED,
            honor_client_model=HONOR_CLIENT_MODEL,
        )

        budget = max(1024, int(TRUNCATE_TARGET_CTX) - int(TRUNCATE_MARGIN_TOKENS))
        if TRUNCATE_ENABLED and raw_prompt_tokens > budget:
            new_messages, trunc_dbg = truncate_messages_inline(
                req.messages,
                budget_tokens=budget,
                tail_tokens=int(TRUNCATE_TAIL_TOKENS),
                use_summary=TRUNCATE_USE_SUMMARY,
                summary_tokens=int(TRUNCATE_SUMMARY_TOKENS),
                session_id=session_id,
                request_id=request_id,
            )
            req.messages = new_messages
            emit_diag("truncation", session_id=session_id, request_id=request_id, **trunc_dbg)

        token_text = _messages_to_token_text(req.messages)
        prompt_tokens, prompt_tok_dbg = count_tokens_smart(
            token_text,
            family="qwen",
            ctx_hint=PUBLIC_CONTEXT_LENGTH,
        )

        if HONOR_CLIENT_MODEL and requested in INTERNAL_MODEL_NAMES:
            chosen = requested
            thinking_tokens = 0
            classifier_used = {"reason": "honor_client_model"}
            emit_diag(
                "routing",
                session_id=session_id,
                request_id=request_id,
                chosen=chosen,
                reason="honor_client_model",
                duration=0.0,
            )
        else:
            chosen, thinking_tokens, classifier_used = choose_model(
                req.messages, session_id=session_id, request_id=request_id
            )

        final_family = _family_for_internal_model(chosen)
        chosen_ctx_hint = int(MODEL_CTX.get(chosen, DEFAULT_MODEL_CTX))
        refined_prompt_tokens, refined_tok_dbg = count_tokens_smart(
            token_text,
            family=final_family,
            ctx_hint=chosen_ctx_hint,
        )

        prompt_tokens = int(refined_prompt_tokens)

        emit_diag(
            "token_count_refined",
            session_id=session_id,
            request_id=request_id,
            chosen=chosen,
            prompt_chars=len(token_text),
            prompt_tokens=int(prompt_tokens),
            token_debug={"before": prompt_tok_dbg, "after": refined_tok_dbg},
        )

        model, ctx_debug = _maybe_escalate_for_context(chosen, prompt_tokens)
        emit_diag(
            "context_check",
            session_id=session_id,
            request_id=request_id,
            **ctx_debug,
        )

        context_limit = int(MODEL_CTX.get(model, DEFAULT_MODEL_CTX))
        _ps_inc(model)

        extra = {}
        if req.options:
            extra["extra_body"] = {"options": req.options}

        if req.stream is False:
            t_model_start = time.perf_counter()
            try:
                resp = router.completion(
                    model=model,
                    messages=[m.model_dump() for m in req.messages],
                    **extra,
                )
            except Exception as e:
                emit_diag(
                    "error_nonstream",
                    session_id=session_id,
                    request_id=request_id,
                    endpoint="/api/chat",
                    model=model,
                    chosen=chosen,
                    classifier=classifier_used,
                    error=str(e),
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                )
                return JSONResponse(status_code=500, content={"error": str(e)})
            finally:
                _ps_dec(model)

            completion_text = ""
            try:
                completion_text = resp.choices[0].message["content"]
            except Exception:
                pass

            completion_tokens, _ctdbg = count_tokens_smart(
                completion_text or "",
                family=_family_for_internal_model(model),
                ctx_hint=context_limit,
            )

            perf = build_perf_stats_ollama(
                model=model,
                base_model=chosen,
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
            emit_diag("perf", session_id=session_id, request_id=request_id, **perf)

            out = {
                "model": model,
                "created_at": created_at,
                "message": {"role": "assistant", "content": completion_text},
                "done": True,
                "done_reason": "stop",
                "total_duration": perf["total_duration"],
                "load_duration": perf["load_duration"],
                "prompt_eval_count": perf["prompt_eval_count"],
                "prompt_eval_duration": perf["prompt_eval_duration"],
                "eval_count": perf["eval_count"],
                "eval_duration": perf["eval_duration"],
            }
            if INCLUDE_X_ROUTER_PERF:
                out["x_router_perf"] = perf
            return JSONResponse(content=out)

        def ndjson_stream():
            t_model_start = time.perf_counter()
            t_first: Optional[float] = None
            completion_text_accum: List[str] = []

            try:
                for chunk in router.completion(
                    model=model,
                    messages=[m.model_dump() for m in req.messages],
                    stream=True,
                    **extra,
                ):
                    if isinstance(chunk, dict):
                        chunk_dict = chunk
                    elif hasattr(chunk, "model_dump"):
                        chunk_dict = chunk.model_dump()
                    elif hasattr(chunk, "dict"):
                        chunk_dict = chunk.dict()
                    else:
                        chunk_dict = {"repr": repr(chunk)}

                    delta_text = ""
                    try:
                        choices = chunk_dict.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            c = delta.get("content")
                            if isinstance(c, str):
                                delta_text = c
                    except Exception:
                        delta_text = ""

                    if t_first is None:
                        t_first = time.perf_counter()

                    if delta_text:
                        completion_text_accum.append(delta_text)
                        payload = {
                            "model": model,
                            "created_at": created_at,
                            "message": {"role": "assistant", "content": delta_text},
                            "done": False,
                        }
                        yield json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"

                full_completion_text = "".join(completion_text_accum)

                completion_tokens, _ctdbg = count_tokens_smart(
                    full_completion_text or "",
                    family=_family_for_internal_model(model),
                    ctx_hint=context_limit,
                )

                perf = build_perf_stats_ollama(
                    model=model,
                    base_model=chosen,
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
                emit_diag("perf", session_id=session_id, request_id=request_id, **perf)

                final_payload = {
                    "model": model,
                    "created_at": created_at,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "total_duration": perf["total_duration"],
                    "load_duration": perf["load_duration"],
                    "prompt_eval_count": perf["prompt_eval_count"],
                    "prompt_eval_duration": perf["prompt_eval_duration"],
                    "eval_count": perf["eval_count"],
                    "eval_duration": perf["eval_duration"],
                }
                if INCLUDE_X_ROUTER_PERF:
                    final_payload["x_router_perf"] = perf

                yield json.dumps(final_payload, separators=(",", ":"), ensure_ascii=False) + "\n"

            except Exception as e:
                emit_diag(
                    "stream_error",
                    session_id=session_id,
                    request_id=request_id,
                    endpoint="/api/chat",
                    model=model,
                    chosen=chosen,
                    classifier=classifier_used,
                    error=str(e),
                    prompt_tokens=int(prompt_tokens),
                    thinking_tokens=int(thinking_tokens),
                )
                err_payload = {
                    "model": model,
                    "created_at": created_at,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "error",
                    "error": str(e),
                }
                yield json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
            finally:
                _ps_dec(model)

        return StreamingResponse(ndjson_stream(), media_type="application/x-ndjson")

    except Exception as e:
        try:
            _ps_dec(model)
        except Exception:
            pass
        emit_diag(
            "fatal_error",
            session_id=session_id,
            request_id=request_id,
            endpoint="/api/chat",
            error=str(e),
            client_model=requested_raw,
            normalized_model=requested,
            chosen=chosen,
            classifier=classifier_used,
            thinking_tokens=int(thinking_tokens),
        )
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/generate")
async def api_generate(req: OllamaGenerateRequest, http_req: FastAPIRequest):
    messages: List[OllamaMessage] = []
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
    return await api_chat(chat_req, http_req)
