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
import asyncio
import uuid
import re
import sqlite3
import threading
import hashlib
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import requests

from fastapi import FastAPI, Query, Request as FastAPIRequest
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator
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
START_TIME = time.time()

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


def _normalize_ollama_api_base(raw: str) -> str:
    """
    LiteLLM ollama/... provider expects native Ollama API base (e.g. :11434),
    not OpenAI-compatible /v1 paths.
    """
    base = (raw or "").strip().rstrip("/")
    if base.endswith("/v1"):
        return base[:-3]
    return base


# Model-to-host mapping (easy manual edits and environment overrides).
# Local model A (host 192.168.2.10)
MODEL_A_NAME = os.getenv("ROUTER_MODEL_A_NAME", "local-qwen3.6-27b-a")
MODEL_A_TAG = os.getenv("ROUTER_MODEL_A_TAG", "qwen3.6:27b")
MODEL_A_API_BASE = _normalize_ollama_api_base(os.getenv("ROUTER_MODEL_A_API_BASE", "http://192.168.2.10:11434"))

# Local model B (host 192.168.2.20)
MODEL_B_NAME = os.getenv("ROUTER_MODEL_B_NAME", "local-qwen3.6-27b-b")
MODEL_B_TAG = os.getenv("ROUTER_MODEL_B_TAG", "qwen3.6:27b")
MODEL_B_API_BASE = _normalize_ollama_api_base(os.getenv("ROUTER_MODEL_B_API_BASE", "http://192.168.2.20:11434"))

# Cloud model (defaulting to host 192.168.2.20 unless overridden)
MODEL_CLOUD_NAME = os.getenv("ROUTER_MODEL_CLOUD_NAME", "cloud-model")
MODEL_CLOUD_TAG = os.getenv("ROUTER_MODEL_CLOUD_TAG", "kimi-k2.6:cloud")
#MODEL_CLOUD_TAG = os.getenv("ROUTER_MODEL_CLOUD_TAG", "qwen3-coder-next:cloud")
MODEL_CLOUD_API_BASE = _normalize_ollama_api_base(os.getenv("ROUTER_MODEL_CLOUD_API_BASE", MODEL_B_API_BASE))
ROUTER_ACTIVE_THRESHOLD = int(os.getenv("ROUTER_ACTIVE_THRESHOLD", "2"))
GEMINI_TRIGGER_ENABLED = False

# Complexity/size routing knobs (to cloud overflow path)
ROUTER_COMPLEX_PROMPT_TOKENS = int(os.getenv("ROUTER_COMPLEX_PROMPT_TOKENS", "128000"))
ROUTER_LARGE_PROMPT_TOKENS = int(os.getenv("ROUTER_LARGE_PROMPT_TOKENS", "200000"))
SMART_MODEL_TRIGGER_PHRASE = os.getenv(
    "ROUTER_SMART_MODEL_TRIGGER_PHRASE",
    "use the smart model",
).strip().lower()
ROUTER_MODEL_TIMEOUT_SECONDS = float(os.getenv("ROUTER_MODEL_TIMEOUT_SECONDS", "180"))
ROUTER_STREAM_IDLE_TIMEOUT_SECONDS = float(os.getenv("ROUTER_STREAM_IDLE_TIMEOUT_SECONDS", "30"))
ROUTER_LOCAL_NONSTREAM_TIMEOUT_SECONDS = float(os.getenv("ROUTER_LOCAL_NONSTREAM_TIMEOUT_SECONDS", "10"))
ROUTER_LOCAL_STREAM_TIMEOUT_SECONDS = float(os.getenv("ROUTER_LOCAL_STREAM_TIMEOUT_SECONDS", "120"))
ROUTER_BACKEND_FAILURE_THRESHOLD = int(os.getenv("ROUTER_BACKEND_FAILURE_THRESHOLD", "1"))
ROUTER_BACKEND_FAILURE_COOLDOWN_SECONDS = float(os.getenv("ROUTER_BACKEND_FAILURE_COOLDOWN_SECONDS", "300"))
ROUTER_BACKEND_PROBE_TIMEOUT_SECONDS = float(os.getenv("ROUTER_BACKEND_PROBE_TIMEOUT_SECONDS", "8"))
ROUTER_BACKEND_COLDSTART_PROBE_ENABLED = os.getenv("ROUTER_BACKEND_COLDSTART_PROBE_ENABLED", "1") == "1"
ROUTER_LITELLM_NUM_RETRIES = int(os.getenv("ROUTER_LITELLM_NUM_RETRIES", "0"))

# Cache repeated classifier prompts to reduce agent-loop latency/cost.
CLASSIFIER_CACHE_ENABLED = os.getenv("ROUTER_CLASSIFIER_CACHE_ENABLED", "1") == "1"
CLASSIFIER_CACHE_TTL_SECONDS = int(os.getenv("ROUTER_CLASSIFIER_CACHE_TTL_SECONDS", "120"))
CLASSIFIER_CACHE_MAX_ENTRIES = int(os.getenv("ROUTER_CLASSIFIER_CACHE_MAX_ENTRIES", "4096"))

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
    ctx_part = int(ctx_hint or 0)
    if len(text) <= 256:
        text_key = text
    else:
        text_key = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    cache_key = f"{family}|{ctx_part}|{text_key}"
    with TOKEN_COUNT_CACHE_LOCK:
        cached = TOKEN_COUNT_CACHE.get(cache_key)
        if cached is not None:
            TOKEN_COUNT_CACHE.move_to_end(cache_key)
            tokens, dbg = cached
            out_dbg = dict(dbg)
            out_dbg["cache_hit"] = True
            return int(tokens), out_dbg

    est = _cheap_token_estimate(text, family=family)
    debug: Dict[str, Any] = {
        "family": family,
        "used_high_cost": False,
        "est_tokens": int(est),
        "final_tokens": int(est),
        "trigger_reason": "none",
        "cache_hit": False,
    }

    if not TOKEN_COUNT_HIGH_COST_ENABLED:
        with TOKEN_COUNT_CACHE_LOCK:
            TOKEN_COUNT_CACHE[cache_key] = (int(est), dict(debug))
            TOKEN_COUNT_CACHE.move_to_end(cache_key)
            while len(TOKEN_COUNT_CACHE) > max(100, TOKEN_COUNT_CACHE_MAX):
                TOKEN_COUNT_CACHE.popitem(last=False)
        return est, debug

    trigger_by_min = est >= TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS
    trigger_by_ctx = False
    if ctx_hint and ctx_hint > 0:
        trigger_by_ctx = est >= int(ctx_hint * TOKEN_COUNT_HF_TRIGGER_PCT_CTX)

    if not (trigger_by_min or trigger_by_ctx):
        debug["trigger_reason"] = "below_threshold"
        with TOKEN_COUNT_CACHE_LOCK:
            TOKEN_COUNT_CACHE[cache_key] = (int(est), dict(debug))
            TOKEN_COUNT_CACHE.move_to_end(cache_key)
            while len(TOKEN_COUNT_CACHE) > max(100, TOKEN_COUNT_CACHE_MAX):
                TOKEN_COUNT_CACHE.popitem(last=False)
        return est, debug

    debug["trigger_reason"] = "min_tokens" if trigger_by_min else "pct_ctx"

    exact = _hf_count_tokens(text, family=family)
    if exact is None:
        debug["trigger_reason"] = debug["trigger_reason"] + "|hf_unavailable"
        with TOKEN_COUNT_CACHE_LOCK:
            TOKEN_COUNT_CACHE[cache_key] = (int(est), dict(debug))
            TOKEN_COUNT_CACHE.move_to_end(cache_key)
            while len(TOKEN_COUNT_CACHE) > max(100, TOKEN_COUNT_CACHE_MAX):
                TOKEN_COUNT_CACHE.popitem(last=False)
        return est, debug

    debug["used_high_cost"] = True
    debug["final_tokens"] = int(exact)
    with TOKEN_COUNT_CACHE_LOCK:
        TOKEN_COUNT_CACHE[cache_key] = (int(exact), dict(debug))
        TOKEN_COUNT_CACHE.move_to_end(cache_key)
        while len(TOKEN_COUNT_CACHE) > max(100, TOKEN_COUNT_CACHE_MAX):
            TOKEN_COUNT_CACHE.popitem(last=False)
    return int(exact), debug


def _family_for_internal_model(model_name: str) -> str:
    if "gpt-oss" in (model_name or ""):
        return "gptoss"
    return "qwen"


# ------------------------------------------------------
# Global State (must exist before lifespan/app startup)
# ------------------------------------------------------
ACTIVE_MODELS: Dict[str, Dict[str, Any]] = {}
CLASSIFIER_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
CLASSIFIER_CACHE_LOCK = threading.Lock()
RESPONSES_STORE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
RESPONSES_STORE_LOCK = threading.Lock()
RESPONSES_STORE_MAX = int(os.getenv("ROUTER_RESPONSES_STORE_MAX", "500"))
BACKEND_HEALTH: Dict[str, Dict[str, Dict[str, Any]]] = {}
BACKEND_HEALTH_LOCK = threading.Lock()
CLOUD_MODEL_STATUS: Dict[str, Any] = {
    "checked_at": 0.0,
    "ok": None,
    "status_code": None,
    "error": "",
    "model_tag": "",
    "api_base": "",
}
CLOUD_MODEL_STATUS_LOCK = threading.Lock()
TOKEN_COUNT_CACHE: "OrderedDict[str, Tuple[int, Dict[str, Any]]]" = OrderedDict()
TOKEN_COUNT_CACHE_LOCK = threading.Lock()
TOKEN_COUNT_CACHE_MAX = int(os.getenv("ROUTER_TOKEN_COUNT_CACHE_MAX", "2000"))

# ------------------------------------------------------
# FastAPI
# ------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_metrics_db()
    _probe_cloud_model_access()
    yield


app = FastAPI(lifespan=lifespan)

# ------------------------------------------------------
# Diagnostics (JSON lines file + structured log line)
# ------------------------------------------------------
DIAG_LOG_DIR = os.getenv("ROUTER_DIAG_LOG_DIR", "/var/log/imbrulo")
DIAG_LOG_FILE = os.getenv("ROUTER_DIAG_LOG_FILE", "router.json")
METRICS_DB_ENABLED = os.getenv("ROUTER_METRICS_DB_ENABLED", "1") == "1"
METRICS_DB_PATH = os.getenv("ROUTER_METRICS_DB_PATH", os.path.join(DIAG_LOG_DIR, "router_metrics.sqlite"))
METRICS_DB_TIMEOUT_SECONDS = float(os.getenv("ROUTER_METRICS_DB_TIMEOUT_SECONDS", "1.5"))
METRICS_DB_LOCK = threading.Lock()


def _bool_to_int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return 1 if v else 0
    return None


def _safe_json_dumps(v: Any) -> str:
    try:
        return json.dumps(v, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return "{}"


def _init_metrics_db() -> None:
    if not METRICS_DB_ENABLED:
        return
    try:
        os.makedirs(os.path.dirname(METRICS_DB_PATH), exist_ok=True)
        with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS router_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_unix REAL NOT NULL,
                    event TEXT NOT NULL,
                    session_id TEXT,
                    request_id TEXT,
                    endpoint TEXT,
                    model TEXT,
                    chosen TEXT,
                    stream INTEGER,
                    duration REAL,
                    total_service_time REAL,
                    model_compute_time REAL,
                    tokens_per_second REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    thinking_tokens INTEGER,
                    total_tokens_used INTEGER,
                    escalated INTEGER,
                    truncated INTEGER,
                    time_to_first_token REAL,
                    status TEXT,
                    error TEXT,
                    classifier_domain TEXT,
                    classifier_subdomain TEXT,
                    classifier_task TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_ts ON router_events(ts_unix)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_event_ts ON router_events(event, ts_unix)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_model_ts ON router_events(model, ts_unix)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS router_responses (
                    response_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT,
                    model TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            for alter_sql in (
                "ALTER TABLE router_events ADD COLUMN time_to_first_token REAL",
                "ALTER TABLE router_events ADD COLUMN status TEXT",
            ):
                try:
                    conn.execute(alter_sql)
                except Exception:
                    pass
            conn.commit()
    except Exception as e:
        logger.warning("metrics_db_init_failed path=%s err=%s", METRICS_DB_PATH, str(e))


def _metrics_insert(payload: Dict[str, Any]) -> None:
    if not METRICS_DB_ENABLED:
        return
    event = payload.get("event")
    classifier = payload.get("classifier") if isinstance(payload.get("classifier"), dict) else {}
    if not classifier and isinstance(payload.get("output"), dict):
        classifier = payload.get("output")
    ctx = payload.get("context_escalation") if isinstance(payload.get("context_escalation"), dict) else {}

    model = payload.get("model")
    if not model and isinstance(payload.get("final"), str):
        model = payload.get("final")

    escalated = _bool_to_int(payload.get("escalated"))
    if escalated is None:
        escalated = _bool_to_int(ctx.get("escalated"))

    if payload.get("error"):
        status = "error"
    elif event in ("perf", "request_end"):
        status = "success"
    else:
        status = None

    row = (
        float(time.time()),
        str(event or ""),
        payload.get("session_id"),
        payload.get("request_id"),
        payload.get("endpoint"),
        model,
        payload.get("chosen"),
        _bool_to_int(payload.get("stream")),
        float(payload.get("duration", 0.0)) if isinstance(payload.get("duration"), (int, float)) else None,
        float(payload.get("total_service_time", 0.0)) if isinstance(payload.get("total_service_time"), (int, float)) else None,
        float(payload.get("model_compute_time", 0.0)) if isinstance(payload.get("model_compute_time"), (int, float)) else None,
        float(payload.get("tokens_per_second", 0.0)) if isinstance(payload.get("tokens_per_second"), (int, float)) else None,
        int(payload.get("prompt_tokens", 0)) if isinstance(payload.get("prompt_tokens"), (int, float)) else None,
        int(payload.get("completion_tokens", 0)) if isinstance(payload.get("completion_tokens"), (int, float)) else None,
        int(payload.get("thinking_tokens", 0)) if isinstance(payload.get("thinking_tokens"), (int, float)) else None,
        int(payload.get("total_tokens_used", 0)) if isinstance(payload.get("total_tokens_used"), (int, float)) else None,
        escalated,
        _bool_to_int(payload.get("truncated")),
        float(payload.get("time_to_first_token", 0.0)) if isinstance(payload.get("time_to_first_token"), (int, float)) else None,
        status,
        payload.get("error"),
        classifier.get("domain") if isinstance(classifier, dict) else None,
        classifier.get("subdomain") if isinstance(classifier, dict) else None,
        classifier.get("task") if isinstance(classifier, dict) else None,
        _safe_json_dumps(payload),
    )

    try:
        with METRICS_DB_LOCK:
            with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
                conn.execute(
                    """
                    INSERT INTO router_events (
                        ts_unix,event,session_id,request_id,endpoint,model,chosen,stream,duration,
                        total_service_time,model_compute_time,tokens_per_second,prompt_tokens,
                        completion_tokens,thinking_tokens,total_tokens_used,escalated,truncated,time_to_first_token,status,error,
                        classifier_domain,classifier_subdomain,classifier_task,payload_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    row,
                )
                conn.commit()
    except Exception as e:
        logger.debug("metrics_db_insert_failed event=%s err=%s", str(event), str(e))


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

    _metrics_insert(payload)


# ------------------------------------------------------
# Model list (internal)
# ------------------------------------------------------
MODEL_LIST = [
    {
        "model_name": MODEL_A_NAME,
        "expense_rank": 10,
        "litellm_params": {
            "model": f"ollama/{MODEL_A_TAG}",
            "api_base": MODEL_A_API_BASE,
            "extra_body": {
                "options": {
                    "num_ctx": 64000,
                }
            },
        },
    },
    {
        "model_name": MODEL_B_NAME,
        "expense_rank": 11,
        "litellm_params": {
            "model": f"ollama/{MODEL_B_TAG}",
            "api_base": MODEL_B_API_BASE,
            "extra_body": {"options": {"num_ctx": 64000}},
        },
    },
    {
        "model_name": MODEL_CLOUD_NAME,
        "expense_rank": 999,
        "litellm_params": {
            "model": f"ollama/{MODEL_CLOUD_TAG}",
            "api_base": MODEL_CLOUD_API_BASE,
            "extra_body": {"options": {"num_ctx": 64000}},
        },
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
LOCAL_BACKEND_MODELS = [MODEL_A_NAME, MODEL_B_NAME]
MODEL_API_BASE: Dict[str, str] = {cfg["model_name"]: str(cfg.get("litellm_params", {}).get("api_base", "")) for cfg in MODEL_LIST}
MODEL_PROVIDER_TAG: Dict[str, str] = {
    cfg["model_name"]: str(cfg.get("litellm_params", {}).get("model", "")).removeprefix("ollama/")
    for cfg in MODEL_LIST
}
# Cloud model = fallback/special path used when complexity, overload, or
# explicit user trigger requires routing away from the local pair.
CLOUD_MODEL_NAME = MODEL_CLOUD_NAME

if TRUNCATE_TARGET_CTX <= 0:
    TRUNCATE_TARGET_CTX = PUBLIC_CONTEXT_LENGTH

router = Router(
    model_list=MODEL_LIST,
    num_retries=ROUTER_LITELLM_NUM_RETRIES,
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


def _backend_mode_key(*, stream: bool) -> str:
    return "stream" if stream else "nonstream"


def _empty_backend_health_state() -> Dict[str, Any]:
    return {
        "fail_count": 0,
        "unhealthy_until": 0.0,
        "last_error": "",
        "last_success_at": 0.0,
        "last_probe_at": 0.0,
    }


def _backend_health_snapshot(model_name: str, *, stream: bool) -> Dict[str, Any]:
    with BACKEND_HEALTH_LOCK:
        rec = BACKEND_HEALTH.get(model_name, {})
        mode_rec = rec.get(_backend_mode_key(stream=stream))
        if not mode_rec:
            return _empty_backend_health_state()
        return dict(mode_rec)


def _backend_is_healthy(model_name: str, *, stream: bool) -> bool:
    if model_name not in LOCAL_BACKEND_MODELS:
        return True
    rec = _backend_health_snapshot(model_name, stream=stream)
    return time.time() >= float(rec.get("unhealthy_until", 0.0))


def _record_backend_success(model_name: str, *, stream: bool) -> None:
    if model_name not in LOCAL_BACKEND_MODELS:
        return
    now = time.time()
    with BACKEND_HEALTH_LOCK:
        rec = BACKEND_HEALTH.setdefault(model_name, {})
        mode_rec = rec.setdefault(_backend_mode_key(stream=stream), _empty_backend_health_state())
        mode_rec["fail_count"] = 0
        mode_rec["unhealthy_until"] = 0.0
        mode_rec["last_error"] = ""
        mode_rec["last_success_at"] = now


def _record_backend_failure(model_name: str, err: Exception, *, stream: bool) -> None:
    if model_name not in LOCAL_BACKEND_MODELS:
        return
    now = time.time()
    err_s = str(err)
    mode_key = _backend_mode_key(stream=stream)
    with BACKEND_HEALTH_LOCK:
        rec = BACKEND_HEALTH.setdefault(model_name, {})
        mode_rec = rec.setdefault(mode_key, _empty_backend_health_state())
        fail_count = int(mode_rec.get("fail_count", 0)) + 1
        mode_rec["fail_count"] = fail_count
        mode_rec["last_error"] = err_s
        if fail_count >= max(1, ROUTER_BACKEND_FAILURE_THRESHOLD):
            mode_rec["unhealthy_until"] = now + max(1.0, ROUTER_BACKEND_FAILURE_COOLDOWN_SECONDS)
            emit_diag(
                "backend_unhealthy",
                model=model_name,
                stream=stream,
                mode=mode_key,
                api_base=MODEL_API_BASE.get(model_name),
                failure_count=fail_count,
                unhealthy_until=mode_rec["unhealthy_until"],
                error=err_s,
            )


def _probe_backend_generation(model_name: str, *, stream: bool) -> bool:
    if model_name not in LOCAL_BACKEND_MODELS:
        return True
    api_base = MODEL_API_BASE.get(model_name, "").rstrip("/")
    model_tag = MODEL_PROVIDER_TAG.get(model_name, "")
    if not api_base or not model_tag:
        return False

    payload = {
        "model": model_tag,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "stream": True,
    }
    try:
        with requests.post(
            f"{api_base}/api/chat",
            json=payload,
            stream=True,
            timeout=(min(3.0, ROUTER_BACKEND_PROBE_TIMEOUT_SECONDS), ROUTER_BACKEND_PROBE_TIMEOUT_SECONDS),
        ) as resp:
            resp.raise_for_status()
            first_chunk = ""
            for raw_chunk in resp.iter_content(chunk_size=64, decode_unicode=True):
                if raw_chunk:
                    first_chunk = str(raw_chunk).strip()
                    break
        if not first_chunk:
            return False
        ok = "\"model\"" in first_chunk or "\"message\"" in first_chunk
        if ok:
            _record_backend_success(model_name, stream=stream)
            with BACKEND_HEALTH_LOCK:
                rec = BACKEND_HEALTH.setdefault(model_name, {})
                mode_rec = rec.setdefault(_backend_mode_key(stream=stream), _empty_backend_health_state())
                mode_rec["last_probe_at"] = time.time()
        return ok
    except Exception as e:
        _record_backend_failure(model_name, e, stream=stream)
        with BACKEND_HEALTH_LOCK:
            rec = BACKEND_HEALTH.setdefault(model_name, {})
            mode_rec = rec.setdefault(_backend_mode_key(stream=stream), _empty_backend_health_state())
            mode_rec["last_probe_at"] = time.time()
        return False


def _fallback_model_after_failure(model_name: str, *, stream: bool) -> Tuple[str, str]:
    if model_name == CLOUD_MODEL_NAME:
        return model_name, "cloud_no_retry"
    candidates = [m for m in LOCAL_BACKEND_MODELS if m != model_name and _backend_is_healthy(m, stream=stream)]
    if candidates:
        candidates.sort(key=lambda m: (_active_count(m), -float(_backend_health_snapshot(m, stream=stream).get("last_success_at", 0.0))))
        return candidates[0], "retry_other_local_backend"
    return CLOUD_MODEL_NAME, "retry_cloud_fallback"


def _rfc3339(dt: datetime) -> str:
    return dt.isoformat()


# ------------------------------------------------------
# Ollama API schemas
# ------------------------------------------------------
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
    tool_choice: Optional[str] = None


class OllamaGenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = True
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[str] = Field(default=None, alias="keep_alive")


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
    model: Optional[str] = None
    input: Any
    stream: Optional[bool] = False
    instructions: Optional[str] = None
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    tools: Optional[List[OpenAIResponsesTool]] = None


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
def now_created_at() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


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


def _responses_input_to_messages(inp: Any) -> List[OllamaMessage]:
    def content_to_text(c: Any) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts: List[str] = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                if isinstance(item, dict):
                    t = item.get("text")
                    if isinstance(t, str):
                        parts.append(t)
                        continue
                    v = item.get("content")
                    if isinstance(v, str):
                        parts.append(v)
            return "\n".join([p for p in parts if p])
        if isinstance(c, dict):
            t = c.get("text")
            if isinstance(t, str):
                return t
            v = c.get("content")
            if isinstance(v, str):
                return v
        return str(c or "")

    messages: List[OllamaMessage] = []

    if isinstance(inp, str):
        return [OllamaMessage(role="user", content=inp)]

    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict):
                role = item.get("role") or "user"
                if role not in ("system", "user", "assistant"):
                    role = "user"
                txt = content_to_text(item.get("content"))
                if txt:
                    messages.append(OllamaMessage(role=role, content=txt))
            else:
                txt = content_to_text(item)
                if txt:
                    messages.append(OllamaMessage(role="user", content=txt))
        return messages

    txt = content_to_text(inp)
    if txt:
        messages.append(OllamaMessage(role="user", content=txt))
    return messages


def _responses_store_put(resp_obj: Dict[str, Any]) -> None:
    rid = resp_obj.get("id")
    if not isinstance(rid, str) or not rid:
        return
    with RESPONSES_STORE_LOCK:
        RESPONSES_STORE[rid] = resp_obj
        RESPONSES_STORE.move_to_end(rid)
        while len(RESPONSES_STORE) > max(50, RESPONSES_STORE_MAX):
            RESPONSES_STORE.popitem(last=False)

    if METRICS_DB_ENABLED:
        try:
            with METRICS_DB_LOCK:
                with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO router_responses (
                            response_id, created_at, status, model, payload_json
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            rid,
                            str(resp_obj.get("created_at") or now_created_at()),
                            str(resp_obj.get("status") or ""),
                            str(resp_obj.get("model") or ""),
                            _safe_json_dumps(resp_obj),
                        ),
                    )
                    conn.commit()
        except Exception as e:
            logger.debug("responses_db_insert_failed response_id=%s err=%s", rid, str(e))


def _responses_store_get(response_id: str) -> Optional[Dict[str, Any]]:
    with RESPONSES_STORE_LOCK:
        obj = RESPONSES_STORE.get(response_id)
        if obj is not None:
            RESPONSES_STORE.move_to_end(response_id)
            return obj

    if not METRICS_DB_ENABLED:
        return None

    try:
        with METRICS_DB_LOCK:
            with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
                row = conn.execute(
                    "SELECT payload_json FROM router_responses WHERE response_id = ?",
                    (response_id,),
                ).fetchone()
        if not row:
            return None
        obj = json.loads(row[0])
        if isinstance(obj, dict):
            with RESPONSES_STORE_LOCK:
                RESPONSES_STORE[response_id] = obj
                RESPONSES_STORE.move_to_end(response_id)
                while len(RESPONSES_STORE) > max(50, RESPONSES_STORE_MAX):
                    RESPONSES_STORE.popitem(last=False)
            return obj
    except Exception as e:
        logger.debug("responses_db_get_failed response_id=%s err=%s", response_id, str(e))

    return None


def _sse_event(event_name: str, payload: Any) -> str:
    return (
        f"event: {event_name}\n"
        f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"
    )


def _openai_error(message: str, *, err_type: str = "server_error", status_code: int = 500) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"message": message, "type": err_type}})


def _extract_text_from_obj(obj: Any) -> str:
    """
    Best-effort text extraction across LiteLLM/OpenAI/Ollama-shaped payloads.
    """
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

    # Pydantic/SDK objects
    try:
        if hasattr(obj, "content") and isinstance(obj.content, str):  # type: ignore[attr-defined]
            return obj.content  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        if hasattr(obj, "message"):
            m = obj.message  # type: ignore[attr-defined]
            if isinstance(m, dict):
                c = m.get("content")
                if isinstance(c, str):
                    return c
            if hasattr(m, "content") and isinstance(m.content, str):  # type: ignore[attr-defined]
                return m.content  # type: ignore[attr-defined]
    except Exception:
        pass

    return ""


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
    return "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages if m.role in ("system", "user", "tool"))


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
            model="local-qwen3.6-27b-a",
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
            m = OllamaMessage(
                role=m.role,
                content=_clip_content(m.content),
                tool_calls=m.tool_calls,
                tool_call_id=m.tool_call_id,
            )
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
        new_m = OllamaMessage(
            role=m.role,
            content=_clip_content(m.content),
            tool_calls=m.tool_calls,
            tool_call_id=m.tool_call_id,
        )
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

    # Local backends overflow to cloud path.
    if chosen in LOCAL_BACKEND_MODELS:
        name = CLOUD_MODEL_NAME
        exp = int(MODEL_EXPENSE.get(name, 999))
        ctx = int(MODEL_CTX.get(name, DEFAULT_MODEL_CTX))
        info.update(
            {
                "escalated": True,
                "final": name,
                "final_ctx": int(ctx),
                "final_expense": int(exp),
                "reason": "prompt_tokens_exceed_local_context",
                "candidates": [{"model": CLOUD_MODEL_NAME, "expense": int(exp), "ctx": int(ctx)}],
            }
        )
        return name, info

    info.update({"escalated": False, "overflow": True, "reason": "already_cloud_or_no_fallback"})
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
def _classifier_cache_key(messages: List[OllamaMessage]) -> str:
    txt = aggregate_text_for_classification(messages)
    raw = f"v2|{txt}"
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()


def _classifier_cache_get(key: str) -> Optional[dict]:
    if not CLASSIFIER_CACHE_ENABLED:
        return None
    now = time.time()
    with CLASSIFIER_CACHE_LOCK:
        item = CLASSIFIER_CACHE.get(key)
        if not item:
            return None
        if now > float(item.get("expires_at", 0.0)):
            CLASSIFIER_CACHE.pop(key, None)
            return None
        CLASSIFIER_CACHE.move_to_end(key)
        return item


def _classifier_cache_set(key: str, output: dict) -> None:
    if not CLASSIFIER_CACHE_ENABLED:
        return
    now = time.time()
    with CLASSIFIER_CACHE_LOCK:
        CLASSIFIER_CACHE[key] = {
            "output": output,
            "expires_at": now + max(5, CLASSIFIER_CACHE_TTL_SECONDS),
            "created_at": now,
        }
        CLASSIFIER_CACHE.move_to_end(key)
        while len(CLASSIFIER_CACHE) > max(32, CLASSIFIER_CACHE_MAX_ENTRIES):
            CLASSIFIER_CACHE.popitem(last=False)


def classify_prompt(messages: List[OllamaMessage], *, session_id: str, request_id: str) -> Tuple[dict, int]:
    start = time.perf_counter()
    text = aggregate_text_for_classification(messages)
    cache_key = _classifier_cache_key(messages)
    cached = _classifier_cache_get(cache_key)
    if cached is not None:
        cached_out = normalize_classifier_output(cached.get("output", {}))
        emit_diag(
            "classifier_cache_hit",
            session_id=session_id,
            request_id=request_id,
            duration=time.perf_counter() - start,
            output=cached_out,
            thinking_tokens=0,
        )
        return cached_out, 0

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
            model="local-qwen3.6-27b-a",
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
    _classifier_cache_set(cache_key, result)
    return result, thinking_tokens


def _active_count(model_name: str) -> int:
    rec = ACTIVE_MODELS.get(model_name) or {}
    try:
        return int(rec.get("active", 0))
    except Exception:
        return 0


def _looks_complex_or_large(messages: List[OllamaMessage], prompt_tokens: int) -> Tuple[bool, Dict[str, Any]]:
    text = aggregate_text_for_classification(messages)
    t = text.lower()
    complex_keywords = [
        "architecture", "design doc", "formal proof", "prove", "derivation",
        "production-ready", "no placeholders", "strict", "exhaustive",
        "multi-step", "tradeoff", "risk analysis", "security review",
    ]
    has_diff = _DIFF_PATTERN.search(text) is not None
    has_stacktrace = any(p.search(text) for p in _STACKTRACE_PATTERNS)
    has_complex_kw = any(k in t for k in complex_keywords)
    long_by_tokens = prompt_tokens >= ROUTER_LARGE_PROMPT_TOKENS
    complex_by_tokens = prompt_tokens >= ROUTER_COMPLEX_PROMPT_TOKENS

    is_complex_or_large = bool(long_by_tokens or (complex_by_tokens and (has_complex_kw or has_diff or has_stacktrace)))
    debug = {
        "prompt_tokens": int(prompt_tokens),
        "complex_by_tokens": bool(complex_by_tokens),
        "long_by_tokens": bool(long_by_tokens),
        "has_complex_kw": bool(has_complex_kw),
        "has_diff": bool(has_diff),
        "has_stacktrace": bool(has_stacktrace),
    }
    return is_complex_or_large, debug


def _choose_local_backend(*, stream: bool) -> Tuple[Optional[str], Dict[str, Any]]:
    a = LOCAL_BACKEND_MODELS[0]
    b = LOCAL_BACKEND_MODELS[1]
    active_a = _active_count(a)
    active_b = _active_count(b)
    threshold = int(ROUTER_ACTIVE_THRESHOLD)
    snap_a = _backend_health_snapshot(a, stream=stream)
    snap_b = _backend_health_snapshot(b, stream=stream)
    healthy_a = _backend_is_healthy(a, stream=stream)
    healthy_b = _backend_is_healthy(b, stream=stream)
    debug = {
        "active_a": active_a,
        "active_b": active_b,
        "threshold": threshold,
        "stream": stream,
        "healthy_a": healthy_a,
        "healthy_b": healthy_b,
        "cooldown_a_remaining_s": max(0.0, float(snap_a.get("unhealthy_until", 0.0)) - time.time()),
        "cooldown_b_remaining_s": max(0.0, float(snap_b.get("unhealthy_until", 0.0)) - time.time()),
    }

    candidates = [m for m in LOCAL_BACKEND_MODELS if _backend_is_healthy(m, stream=stream)]
    if not candidates:
        debug["reason"] = "all_local_backends_unhealthy"
        return None, debug

    if ROUTER_BACKEND_COLDSTART_PROBE_ENABLED and len(candidates) > 1:
        same_active = _active_count(candidates[0]) == _active_count(candidates[1])
        no_history = all(
            float(_backend_health_snapshot(m, stream=stream).get("last_success_at", 0.0)) <= 0.0
            and float(_backend_health_snapshot(m, stream=stream).get("last_probe_at", 0.0)) <= 0.0
            for m in candidates
        )
        if same_active and no_history:
            for candidate in list(candidates):
                if _probe_backend_generation(candidate, stream=stream):
                    debug["reason"] = "coldstart_probe_success"
                    debug["probed"] = candidate
                    return candidate, debug
            debug["reason"] = "coldstart_probe_failed"
            return None, debug

    available = [m for m in candidates if _active_count(m) <= threshold]
    if not available:
        debug["reason"] = "healthy_backends_over_threshold"
        return None, debug

    available.sort(key=lambda m: (_active_count(m), -float(_backend_health_snapshot(m, stream=stream).get("last_success_at", 0.0))))
    debug["reason"] = "least_active_healthy"
    return available[0], debug


def choose_model(
    messages: List[OllamaMessage],
    *,
    session_id: str,
    request_id: str,
    prompt_tokens: int,
    stream: bool,
) -> Tuple[str, int, dict]:
    t0 = time.perf_counter()

    # Explicit user override: "use the smart model" forces cloud model path.
    trigger_text = aggregate_text_for_classification(messages).lower()
    if SMART_MODEL_TRIGGER_PHRASE and SMART_MODEL_TRIGGER_PHRASE in trigger_text:
        cls = {
            "domain": "general",
            "reason": "smart_model_trigger_phrase",
            "trigger_phrase": SMART_MODEL_TRIGGER_PHRASE,
        }
        emit_diag(
            "routing",
            session_id=session_id,
            request_id=request_id,
            chosen=CLOUD_MODEL_NAME,
            classifier=cls,
            thinking_tokens=0,
            duration=time.perf_counter() - t0,
        )
        return CLOUD_MODEL_NAME, 0, cls

    is_complex_or_large, complexity_debug = _looks_complex_or_large(messages, prompt_tokens)
    if is_complex_or_large:
        cls = {
            "domain": "general",
            "reason": "complex_or_large_to_cloud",
            "complexity_debug": complexity_debug,
        }
        emit_diag(
            "routing",
            session_id=session_id,
            request_id=request_id,
            chosen=CLOUD_MODEL_NAME,
            classifier=cls,
            thinking_tokens=0,
            duration=time.perf_counter() - t0,
        )
        return CLOUD_MODEL_NAME, 0, cls

    local_model, lb_debug = _choose_local_backend(stream=stream)
    if local_model is None:
        cls = {
            "domain": "general",
            "reason": "local_overflow_to_cloud",
            "load_balancer": lb_debug,
            "complexity_debug": complexity_debug,
        }
        emit_diag(
            "routing",
            session_id=session_id,
            request_id=request_id,
            chosen=CLOUD_MODEL_NAME,
            classifier=cls,
            thinking_tokens=0,
            duration=time.perf_counter() - t0,
        )
        return CLOUD_MODEL_NAME, 0, cls

    cls = {
        "domain": "general",
        "reason": "default_local_27b",
        "load_balancer": lb_debug,
        "complexity_debug": complexity_debug,
    }
    emit_diag(
        "routing",
        session_id=session_id,
        request_id=request_id,
        chosen=local_model,
        classifier=cls,
        thinking_tokens=0,
        duration=time.perf_counter() - t0,
    )
    return local_model, 0, cls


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
        "capabilities": {
            "tools": True,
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
# Dashboard / Metrics API (SQLite-backed)
# ------------------------------------------------------
def _db_fetchone(sql: str, params: Tuple[Any, ...] = ()) -> Dict[str, Any]:
    with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else {}


def _db_fetchall(sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
    with sqlite3.connect(METRICS_DB_PATH, timeout=METRICS_DB_TIMEOUT_SECONDS) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    vals = sorted(values)
    n = len(vals)
    if n == 1:
        return float(vals[0])
    idx = int(max(0, min(n - 1, round((pct / 100.0) * (n - 1)))))
    return float(vals[idx])


def _backend_health_for_dashboard() -> List[Dict[str, Any]]:
    now = time.time()
    rows: List[Dict[str, Any]] = []
    for model_name in LOCAL_BACKEND_MODELS:
        for stream in (False, True):
            snap = _backend_health_snapshot(model_name, stream=stream)
            rows.append(
                {
                    "model": model_name,
                    "mode": _backend_mode_key(stream=stream),
                    "api_base": MODEL_API_BASE.get(model_name, ""),
                    "healthy": _backend_is_healthy(model_name, stream=stream),
                    "active": _active_count(model_name),
                    "fail_count": int(snap.get("fail_count", 0)),
                    "cooldown_remaining_s": max(0.0, float(snap.get("unhealthy_until", 0.0)) - now),
                    "last_success_at": float(snap.get("last_success_at", 0.0) or 0.0),
                    "last_probe_at": float(snap.get("last_probe_at", 0.0) or 0.0),
                    "last_error": str(snap.get("last_error", "") or ""),
                }
            )
    return rows


def _cloud_status_snapshot() -> Dict[str, Any]:
    with CLOUD_MODEL_STATUS_LOCK:
        return dict(CLOUD_MODEL_STATUS)


def _probe_cloud_model_access() -> Dict[str, Any]:
    api_base = MODEL_CLOUD_API_BASE.rstrip("/")
    payload = {
        "model": MODEL_CLOUD_TAG,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "stream": False,
    }
    checked_at = time.time()
    status: Dict[str, Any] = {
        "checked_at": checked_at,
        "ok": False,
        "status_code": None,
        "error": "",
        "model_tag": MODEL_CLOUD_TAG,
        "api_base": api_base,
    }
    try:
        resp = requests.post(
            f"{api_base}/api/chat",
            json=payload,
            timeout=(3.0, 8.0),
        )
        status["status_code"] = int(resp.status_code)
        body_text = resp.text[:1000]
        if resp.status_code >= 400:
            status["error"] = body_text
        else:
            data = resp.json()
            status["ok"] = bool(_extract_text_from_obj(data))
            if not status["ok"]:
                status["error"] = "cloud probe returned no text"
    except Exception as e:
        status["error"] = str(e)

    with CLOUD_MODEL_STATUS_LOCK:
        CLOUD_MODEL_STATUS.update(status)

    emit_diag(
        "cloud_probe",
        model=CLOUD_MODEL_NAME,
        model_tag=MODEL_CLOUD_TAG,
        api_base=api_base,
        ok=status.get("ok"),
        status_code=status.get("status_code"),
        error=status.get("error"),
    )
    return dict(status)


@app.get("/api/dashboard/metrics")
async def api_dashboard_metrics(window_minutes: int = Query(default=60, ge=1, le=10080)):
    if not METRICS_DB_ENABLED:
        return JSONResponse(status_code=400, content={"error": "ROUTER_METRICS_DB_ENABLED=0"})

    try:
        cutoff_ts = float(time.time() - (window_minutes * 60))
        bucket_seconds = 300 if window_minutes <= 240 else 1800

        totals = _db_fetchone(
            """
            SELECT
                COALESCE(SUM(CASE WHEN event='request_start' THEN 1 ELSE 0 END), 0) AS request_count,
                COALESCE(SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END), 0) AS perf_count,
                COALESCE(SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error','classifier_error') THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(CASE WHEN event='truncation' AND truncated=1 THEN 1 ELSE 0 END), 0) AS truncation_count,
                COALESCE(SUM(CASE WHEN event='context_check' AND escalated=1 THEN 1 ELSE 0 END), 0) AS escalation_count
            FROM router_events
            WHERE ts_unix >= ?
            """,
            (cutoff_ts,),
        )

        perf_rows = _db_fetchall(
            "SELECT total_service_time, tokens_per_second, time_to_first_token, prompt_tokens, completion_tokens, thinking_tokens, model FROM router_events WHERE event='perf' AND ts_unix >= ?",
            (cutoff_ts,),
        )
        latencies = [float(r["total_service_time"]) for r in perf_rows if isinstance(r.get("total_service_time"), (int, float))]
        tps = [float(r["tokens_per_second"]) for r in perf_rows if isinstance(r.get("tokens_per_second"), (int, float))]
        ttft = [float(r["time_to_first_token"]) for r in perf_rows if isinstance(r.get("time_to_first_token"), (int, float))]

        model_mix = _db_fetchall(
            """
            SELECT COALESCE(model,'unknown') AS model, COUNT(*) AS count
            FROM router_events
            WHERE event='perf' AND ts_unix >= ?
            GROUP BY COALESCE(model,'unknown')
            ORDER BY count DESC
            LIMIT 12
            """,
            (cutoff_ts,),
        )

        route_mix = _db_fetchall(
            """
            SELECT COALESCE(chosen,'unknown') AS chosen, COUNT(*) AS count
            FROM router_events
            WHERE event='routing' AND ts_unix >= ?
            GROUP BY COALESCE(chosen,'unknown')
            ORDER BY count DESC
            LIMIT 12
            """,
            (cutoff_ts,),
        )

        classifier_sources = _db_fetchone(
            """
            SELECT
                COALESCE(SUM(CASE WHEN event='routing_classifier_skipped' THEN 1 ELSE 0 END),0) AS preclassify,
                COALESCE(SUM(CASE WHEN event='classifier' THEN 1 ELSE 0 END),0) AS llm_classifier,
                COALESCE(SUM(CASE WHEN event='classifier_cache_hit' THEN 1 ELSE 0 END),0) AS classifier_cache_hit
            FROM router_events
            WHERE ts_unix >= ?
            """,
            (cutoff_ts,),
        )

        model_outcomes = _db_fetchall(
            """
            SELECT
                COALESCE(model, 'unknown') AS model,
                COALESCE(SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END), 0) AS success_count,
                COALESCE(SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error') THEN 1 ELSE 0 END), 0) AS error_count
            FROM router_events
            WHERE ts_unix >= ?
              AND model IS NOT NULL
            GROUP BY COALESCE(model, 'unknown')
            HAVING (
                COALESCE(SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END), 0) +
                COALESCE(SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error') THEN 1 ELSE 0 END), 0)
            ) > 0
            ORDER BY (success_count + error_count) DESC
            LIMIT 12
            """,
            (cutoff_ts,),
        )
        for r in model_outcomes:
            s = int(r.get("success_count", 0) or 0)
            e = int(r.get("error_count", 0) or 0)
            total = s + e
            r["total"] = total
            r["success_rate"] = (float(s) / float(total)) if total > 0 else None

        trend_rows = _db_fetchall(
            """
            SELECT
                CAST(ts_unix / ? AS INTEGER) AS bucket,
                COALESCE(SUM(CASE WHEN event='request_start' THEN 1 ELSE 0 END), 0) AS requests,
                COALESCE(SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END), 0) AS completed,
                COALESCE(SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error','classifier_error') THEN 1 ELSE 0 END), 0) AS errors,
                COALESCE(AVG(CASE WHEN event='perf' THEN total_service_time ELSE NULL END), NULL) AS avg_latency_s
            FROM router_events
            WHERE ts_unix >= ?
            GROUP BY CAST(ts_unix / ? AS INTEGER)
            ORDER BY bucket ASC
            """,
            (bucket_seconds, cutoff_ts, bucket_seconds),
        )
        trend: List[Dict[str, Any]] = []
        for r in trend_rows:
            b = int(r.get("bucket", 0) or 0)
            ts_bucket = b * bucket_seconds
            trend.append(
                {
                    "timestamp": datetime.fromtimestamp(float(ts_bucket), tz=timezone.utc).isoformat().replace("+00:00", "Z"),
                    "requests": int(r.get("requests", 0) or 0),
                    "completed": int(r.get("completed", 0) or 0),
                    "errors": int(r.get("errors", 0) or 0),
                    "avg_latency_s": float(r["avg_latency_s"]) if isinstance(r.get("avg_latency_s"), (int, float)) else None,
                }
            )

        recent_errors = _db_fetchall(
            """
            SELECT ts_unix, event, model, endpoint, error
            FROM router_events
            WHERE ts_unix >= ?
              AND event IN ('error_nonstream','stream_error','fatal_error','classifier_error')
            ORDER BY ts_unix DESC
            LIMIT 25
            """,
            (cutoff_ts,),
        )
        for e in recent_errors:
            e["timestamp"] = datetime.fromtimestamp(float(e["ts_unix"]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
            e.pop("ts_unix", None)

        payload = {
            "window_minutes": int(window_minutes),
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "bucket_seconds": int(bucket_seconds),
            "cloud_model": _cloud_status_snapshot(),
            "totals": {
                "requests": int(totals.get("request_count", 0) or 0),
                "completed": int(totals.get("perf_count", 0) or 0),
                "errors": int(totals.get("error_count", 0) or 0),
                "truncations": int(totals.get("truncation_count", 0) or 0),
                "escalations": int(totals.get("escalation_count", 0) or 0),
            },
            "rates": {
                "success_rate": (
                    float(totals.get("completed", 0) or 0)
                    / float((totals.get("completed", 0) or 0) + (totals.get("errors", 0) or 0))
                ) if ((totals.get("completed", 0) or 0) + (totals.get("errors", 0) or 0)) > 0 else None,
                "error_rate": (
                    float(totals.get("errors", 0) or 0) / float(totals.get("requests", 0) or 1)
                ) if (totals.get("requests", 0) or 0) > 0 else None,
                "truncation_rate": (
                    float(totals.get("truncations", 0) or 0) / float(totals.get("requests", 0) or 1)
                ) if (totals.get("requests", 0) or 0) > 0 else None,
                "escalation_rate": (
                    float(totals.get("escalations", 0) or 0) / float(totals.get("requests", 0) or 1)
                ) if (totals.get("requests", 0) or 0) > 0 else None,
            },
            "latency": {
                "avg_s": (sum(latencies) / len(latencies)) if latencies else None,
                "p50_s": _percentile(latencies, 50.0),
                "p95_s": _percentile(latencies, 95.0),
            },
            "ttft": {
                "avg_s": (sum(ttft) / len(ttft)) if ttft else None,
                "p50_s": _percentile(ttft, 50.0),
                "p95_s": _percentile(ttft, 95.0),
            },
            "throughput": {
                "avg_tokens_per_second": (sum(tps) / len(tps)) if tps else None,
            },
            "classifier_sources": {
                "preclassify": int(classifier_sources.get("preclassify", 0) or 0),
                "llm_classifier": int(classifier_sources.get("llm_classifier", 0) or 0),
                "classifier_cache_hit": int(classifier_sources.get("classifier_cache_hit", 0) or 0),
                "cache_hit_rate": (
                    float(classifier_sources.get("classifier_cache_hit", 0) or 0)
                    / float((classifier_sources.get("classifier_cache_hit", 0) or 0) + (classifier_sources.get("llm_classifier", 0) or 0))
                ) if ((classifier_sources.get("classifier_cache_hit", 0) or 0) + (classifier_sources.get("llm_classifier", 0) or 0)) > 0 else None,
            },
            "model_mix": model_mix,
            "model_outcomes": model_outcomes,
            "route_mix": route_mix,
            "trend": trend,
            "recent_errors": recent_errors,
            "backend_health": _backend_health_for_dashboard(),
        }
        return JSONResponse(content=payload)
    except Exception as e:
        emit_diag("dashboard_error", endpoint="/api/dashboard/metrics", error=str(e))
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/health")
async def api_health():
    return JSONResponse(content={
        "pid": PID,
        "hostname": HOSTNAME,
        "started_at": datetime.fromtimestamp(START_TIME, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "version": "2025-04-25-v2",
        "metrics_db_enabled": METRICS_DB_ENABLED,
        "metrics_db_path": METRICS_DB_PATH,
        "local_backends": LOCAL_BACKEND_MODELS,
        "cloud_model": CLOUD_MODEL_NAME,
    })


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page():
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Router Dashboard</title>
<style>
:root{
  --bg:#f3f7fb;--card:#ffffff;--ink:#122033;--muted:#5b708a;--accent:#0f766e;--warn:#b91c1c;--line:#d6e2ef;
}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:linear-gradient(160deg,#eef5ff,#f8fcff);color:var(--ink)}
.wrap{max-width:1100px;margin:0 auto;padding:20px}
.top{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.title{font-size:22px;font-weight:700}
.controls{display:flex;gap:8px;align-items:center}
select,button{padding:8px 10px;border:1px solid var(--line);border-radius:10px;background:#fff}
button{background:var(--accent);color:#fff;border-color:var(--accent);cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin-top:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px}
.k{font-size:12px;color:var(--muted)}
.v{font-size:24px;font-weight:700;margin-top:4px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--line);white-space:nowrap}
.err{color:var(--warn);font-size:12px;white-space:normal}
@media(max-width:900px){.row{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="title">Router Metrics Dashboard</div>
    <div class="controls">
      <label for="win">Window</label>
      <select id="win">
        <option value="1">1m</option>
        <option value="5">5m</option>
        <option value="15">15m</option>
        <option value="60" selected>60m</option>
        <option value="240">4h</option>
        <option value="1440">24h</option>
      </select>
      <button id="refresh">Refresh</button>
    </div>
  </div>
  <div id="stamp" class="k" style="margin-top:8px"></div>
  <div id="cloud_warning" class="panel" style="display:none;margin-top:12px;border-color:#f3caca;background:#fff6f6"></div>
  <div class="grid" id="cards"></div>
  <div class="row">
    <div class="panel"><h3>Model Mix</h3><table id="model_mix"></table></div>
    <div class="panel"><h3>Route Mix</h3><table id="route_mix"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Model Outcomes</h3><table id="model_outcomes"></table></div>
    <div class="panel"><h3>Classifier Sources</h3><table id="classifier"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Trend</h3><table id="trend"></table></div>
    <div class="panel"><h3>Recent Errors</h3><table id="errors"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Backend Health</h3><table id="backend_health"></table></div>
    <div class="panel"><h3>Backend Notes</h3><div id="backend_notes" class="k" style="white-space:normal;line-height:1.5"></div></div>
  </div>
</div>
<script>
const fmt = (x, d=2) => (x===null || x===undefined) ? "-" : Number(x).toFixed(d);
const pct = (x) => (x===null || x===undefined) ? "-" : `${(Number(x) * 100).toFixed(1)}%`;
const secs = (x) => (x===null || x===undefined) ? "-" : `${Number(x).toFixed(1)}s`;
function makeTable(el, headers, rows){
  const h = "<tr>"+headers.map(x=>`<th>${x}</th>`).join("")+"</tr>";
  const b = rows.length ? rows.map(r => "<tr>"+r.map(c=>`<td>${c ?? "-"}</td>`).join("")+"</tr>").join("") : `<tr><td colspan="${headers.length}">No data</td></tr>`;
  el.innerHTML = h+b;
}
function cards(m){
  const items = [
    ["Requests", m.totals.requests],
    ["Completed", m.totals.completed],
    ["Errors", m.totals.errors],
    ["Truncations", m.totals.truncations],
    ["Escalations", m.totals.escalations],
    ["Success Rate", pct(m.rates.success_rate)],
    ["Error Rate", pct(m.rates.error_rate)],
    ["Latency p95 (s)", fmt(m.latency.p95_s,3)],
    ["TTFT p95 (s)", fmt(m.ttft.p95_s,3)],
    ["Latency avg (s)", fmt(m.latency.avg_s,3)],
    ["Avg tok/s", fmt(m.throughput.avg_tokens_per_second,1)],
    ["Classifier Cache Hit", pct(m.classifier_sources.cache_hit_rate)],
  ];
  return items.map(([k,v])=>`<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
}
async function load(){
  try {
  const w = document.getElementById("win").value;
  const r = await fetch(`/api/dashboard/metrics?window_minutes=${w}&_cb=${Date.now()}`);
  if (!r.ok) {
    document.getElementById("stamp").textContent = `HTTP ${r.status} ${r.statusText}`;
    return;
  }
  const m = await r.json();
  if (m.error) {
    document.getElementById("stamp").textContent = `API error: ${m.error}`;
    return;
  }
  document.getElementById("stamp").textContent = `Updated ${m.generated_at} (last ${m.window_minutes}m)`;
  const cloud = m.cloud_model || {};
  const cloudWarn = document.getElementById("cloud_warning");
  if (cloud.ok === false) {
    cloudWarn.style.display = "block";
    cloudWarn.innerHTML = `<strong>Cloud model unavailable</strong><div class="k" style="margin-top:6px">Configured model: ${cloud.model_tag || "-"}<br/>API base: ${cloud.api_base || "-"}<br/>Error: <span class='err'>${String(cloud.error || "unknown error").slice(0,240)}</span></div>`;
  } else {
    cloudWarn.style.display = "none";
    cloudWarn.innerHTML = "";
  }
  document.getElementById("cards").innerHTML = cards(m);
  makeTable(document.getElementById("model_mix"), ["Model","Count"], (m.model_mix||[]).map(x=>[x.model, x.count]));
  makeTable(document.getElementById("route_mix"), ["Chosen Route","Count"], (m.route_mix||[]).map(x=>[x.chosen, x.count]));
  makeTable(document.getElementById("model_outcomes"), ["Model","Success","Errors","Success Rate"], (m.model_outcomes||[]).map(x=>[
    x.model, x.success_count, x.error_count, pct(x.success_rate)
  ]));
  makeTable(document.getElementById("classifier"), ["Source","Count"], [
    ["preclassify", m.classifier_sources.preclassify],
    ["llm_classifier", m.classifier_sources.llm_classifier],
    ["classifier_cache_hit", m.classifier_sources.classifier_cache_hit],
    ["cache_hit_rate", pct(m.classifier_sources.cache_hit_rate)]
  ]);
  makeTable(document.getElementById("trend"), ["Time","Req","Done","Err","Avg Lat (s)"], (m.trend||[]).map(x=>[
    x.timestamp, x.requests, x.completed, x.errors, fmt(x.avg_latency_s, 3)
  ]);
  makeTable(document.getElementById("errors"), ["Time","Event","Model","Endpoint","Error"], (m.recent_errors||[]).map(x=>[
    x.timestamp, x.event, x.model || "-", x.endpoint || "-", `<span class='err'>${(x.error || "").slice(0,160)}</span>`
  ]));
  makeTable(document.getElementById("backend_health"), ["Model","Mode","Healthy","Active","Fails","Cooldown","Last Error"], (m.backend_health||[]).map(x=>[
    x.model, x.mode, x.healthy ? "yes" : "no", x.active, x.fail_count, secs(x.cooldown_remaining_s), `<span class='err'>${(x.last_error || "").slice(0,120)}</span>`
  ]));
  const streamBad = (m.backend_health||[]).filter(x => x.mode === "stream" && !x.healthy).length;
  const nonstreamBad = (m.backend_health||[]).filter(x => x.mode === "nonstream" && !x.healthy).length;
  document.getElementById("backend_notes").innerHTML = `Unhealthy stream backends: ${streamBad}<br/>Unhealthy non-stream backends: ${nonstreamBad}<br/>Cloud model ready: ${cloud.ok === true ? "yes" : cloud.ok === false ? "no" : "unknown"}<br/>Backend health is now tracked separately for stream and non-stream routing.`;
  } catch (err) {
    document.getElementById("stamp").textContent = `Dashboard error: ${err.message || err}`;
    console.error(err);
  }
}
document.getElementById("refresh").addEventListener("click", load);
document.getElementById("win").addEventListener("change", load);
// Use recursive setTimeout instead of setInterval to avoid overlapping requests
let __dashboard_timer = null;
function scheduleNextLoad() {
  __dashboard_timer = setTimeout(() => { load().finally(scheduleNextLoad); }, 15000);
}
scheduleNextLoad();
load();
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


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
    model = "local-qwen3.6-27b-a"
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

        # Tool calling detection (needed early for diagnostics)
        has_tools = req.tools is not None and len(req.tools) > 0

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
            has_tools=has_tools,
            num_tools=len(req.tools) if req.tools else 0,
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
                req.messages,
                session_id=session_id,
                request_id=request_id,
                prompt_tokens=int(prompt_tokens),
                stream=bool(req.stream),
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

        extra = {}
        if req.options:
            extra["extra_body"] = {"options": req.options}
        extra["timeout"] = ROUTER_MODEL_TIMEOUT_SECONDS
        if model in LOCAL_BACKEND_MODELS:
            extra["timeout"] = min(
                float(extra["timeout"]),
                float(ROUTER_LOCAL_STREAM_TIMEOUT_SECONDS),
            )

        # Tool calling support
        if has_tools:
            lite_tools = [t.model_dump(exclude_none=True) for t in req.tools]
            extra["tools"] = lite_tools
            if req.tool_choice:
                extra["tool_choice"] = req.tool_choice

        if req.stream is False:
            t_model_start = time.perf_counter()
            current_model = model
            call_messages = [m.model_dump() for m in req.messages]

            async def _run_nonstream_once(call_model: str):
                call_extra = dict(extra)
                if call_model in LOCAL_BACKEND_MODELS:
                    call_extra["timeout"] = min(
                        float(call_extra.get("timeout", ROUTER_MODEL_TIMEOUT_SECONDS)),
                        float(ROUTER_LOCAL_NONSTREAM_TIMEOUT_SECONDS),
                    )
                _ps_inc(call_model)
                try:
                    resp_obj = await asyncio.wait_for(
                        asyncio.to_thread(
                            router.completion,
                            model=call_model,
                            messages=call_messages,
                            **call_extra,
                        ),
                        timeout=float(call_extra.get("timeout", ROUTER_MODEL_TIMEOUT_SECONDS)) + 2.0,
                    )
                    _record_backend_success(call_model, stream=False)
                    return resp_obj
                except Exception as e:
                    _record_backend_failure(call_model, e, stream=False)
                    raise
                finally:
                    _ps_dec(call_model)

            try:
                resp = await _run_nonstream_once(current_model)
            except Exception as e:
                retry_model, retry_reason = _fallback_model_after_failure(current_model, stream=False)
                if retry_model != current_model:
                    emit_diag(
                        "backend_retry",
                        session_id=session_id,
                        request_id=request_id,
                        endpoint="/api/chat",
                        failed_model=current_model,
                        retry_model=retry_model,
                        reason=retry_reason,
                        error=str(e),
                    )
                    current_model = retry_model
                    context_limit = int(MODEL_CTX.get(current_model, DEFAULT_MODEL_CTX))
                    try:
                        resp = await _run_nonstream_once(current_model)
                    except Exception as retry_err:
                        emit_diag(
                            "error_nonstream",
                            session_id=session_id,
                            request_id=request_id,
                            endpoint="/api/chat",
                            model=current_model,
                            chosen=chosen,
                            classifier=classifier_used,
                            error=str(retry_err),
                            initial_error=str(e),
                            prompt_tokens=int(prompt_tokens),
                            thinking_tokens=int(thinking_tokens),
                        )
                        return JSONResponse(status_code=500, content={"error": str(retry_err)})
                else:
                    status_code = 500
                    err_s = str(e)
                    if "requires a subscription" in err_s.lower():
                        status_code = 503
                    emit_diag(
                        "error_nonstream",
                        session_id=session_id,
                        request_id=request_id,
                        endpoint="/api/chat",
                        model=current_model,
                        chosen=chosen,
                        classifier=classifier_used,
                        error=str(e),
                        prompt_tokens=int(prompt_tokens),
                        thinking_tokens=int(thinking_tokens),
                    )
                    return JSONResponse(status_code=status_code, content={"error": err_s})

            completion_text = ""
            tool_calls_out = None
            done_reason = "stop"
            try:
                # Handle both dict and object-style LiteLLM responses
                choice0 = resp.choices[0] if hasattr(resp, "choices") else resp.get("choices", [None])[0]
                completion_text = _extract_text_from_obj(choice0)

                # Extract tool_calls from LiteLLM response
                raw_tool_calls = None
                try:
                    choice_msg = choice0.message if hasattr(choice0, "message") else (choice0.get("message", {}) if isinstance(choice0, dict) else {})
                except Exception:
                    choice_msg = None
                if choice_msg is not None:
                    try:
                        raw_tool_calls = choice_msg.get("tool_calls", None) if isinstance(choice_msg, dict) else getattr(choice_msg, "tool_calls", None)
                    except Exception:
                        pass
                if raw_tool_calls and len(raw_tool_calls) > 0:
                    done_reason = "tool_calls"
                    tool_calls_out = []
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
                        tool_calls_out.append({
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": tc_name,
                                "arguments": str(tc_args),
                            },
                        })
            except Exception:
                pass
            # Emit tool_calls diagnostics after extraction completes
            if tool_calls_out:
                emit_diag(
                    "tool_calls",
                    session_id=session_id,
                    request_id=request_id,
                    num_tool_calls=len(tool_calls_out),
                    tool_names=[tc["function"]["name"] for tc in tool_calls_out],
                    model=current_model,
                )

            completion_tokens, _ctdbg = count_tokens_smart(
                completion_text or "",
                family=_family_for_internal_model(model),
                ctx_hint=context_limit,
            )

            perf = build_perf_stats_ollama(
                model=current_model,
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

            msg_body = {"role": "assistant", "content": completion_text}
            if tool_calls_out:
                msg_body["tool_calls"] = tool_calls_out
            out = {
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
            if INCLUDE_X_ROUTER_PERF:
                out["x_router_perf"] = perf
            return JSONResponse(content=out)

        def _stream_once(stream_model: str, stream_extra: dict):
            t_model_start = time.perf_counter()
            t_first = None
            completion_text_accum = []
            
            _ps_inc(stream_model)
            try:
                for chunk in router.completion(
                    model=stream_model,
                    messages=[m.model_dump() for m in req.messages],
                    stream=True,
                    **stream_extra,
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
                    stream_tool_calls = []
                    try:
                        choices = chunk_dict.get("choices") or []
                        if choices:
                            delta_text = _extract_text_from_obj(choices[0])
                            try:
                                delta_obj = choices[0].get("delta", {})
                                if delta_obj:
                                    raw_stc = delta_obj.get("tool_calls", None)
                                    if not raw_stc:
                                        raw_stc = getattr(delta_obj, "tool_calls", None)
                                    if raw_stc and isinstance(raw_stc, list):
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
                                            stream_tool_calls.append({
                                                "index": 0,
                                                "id": tc_id,
                                                "type": "function",
                                                "function": {"name": tc_name, "arguments": tc_args},
                                            })
                            except Exception:
                                pass
                        if not delta_text:
                            delta_text = _extract_text_from_obj(chunk_dict)
                    except Exception:
                        delta_text = ""
            
                    if t_first is None:
                        t_first = time.perf_counter()
            
                    if delta_text:
                        completion_text_accum.append(delta_text)
                        payload = {
                            "model": stream_model,
                            "created_at": created_at,
                            "message": {"role": "assistant", "content": delta_text},
                            "done": False,
                        }
                        yield json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
                    elif stream_tool_calls:
                        for stc in stream_tool_calls:
                            tpayload = {
                                "model": stream_model,
                                "created_at": created_at,
                                "message": {"role": "assistant", "tool_calls": [stc]},
                                "done": False,
                            }
                            yield json.dumps(tpayload, separators=(",", ":"), ensure_ascii=False) + "\n"
            
                full_completion_text = "".join(completion_text_accum)
            
                completion_tokens, _ctdbg = count_tokens_smart(
                    full_completion_text or "",
                    family=_family_for_internal_model(stream_model),
                    ctx_hint=context_limit,
                )
            
                perf = build_perf_stats_ollama(
                    model=stream_model,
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
                _record_backend_success(stream_model, stream=True)
            
                final_payload = {
                    "model": stream_model,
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
                _record_backend_failure(stream_model, e, stream=True)
                raise
            finally:
                _ps_dec(stream_model)
            
        def ndjson_stream():
            current_stream_model = model
            try:
                yield from _stream_once(current_stream_model, extra)
                return
            except Exception as e:
                retry_model, retry_reason = _fallback_model_after_failure(current_stream_model, stream=True)
                if retry_model != current_stream_model:
                    emit_diag(
                        "backend_retry",
                        session_id=session_id,
                        request_id=request_id,
                        endpoint="/api/chat",
                        failed_model=current_stream_model,
                        retry_model=retry_model,
                        reason=retry_reason,
                        error=str(e),
                    )
                    try:
                        yield from _stream_once(retry_model, extra)
                        return
                    except Exception as retry_err:
                        _record_backend_failure(retry_model, retry_err, stream=True)
                        emit_diag(
                            "stream_error",
                            session_id=session_id,
                            request_id=request_id,
                            endpoint="/api/chat",
                            model=retry_model,
                            chosen=chosen,
                            classifier=classifier_used,
                            error=str(retry_err),
                            initial_error=str(e),
                            prompt_tokens=int(prompt_tokens),
                            thinking_tokens=int(thinking_tokens),
                        )
                        err_payload = {
                            "model": retry_model,
                            "created_at": created_at,
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "error",
                            "error": str(retry_err),
                        }
                        yield json.dumps(err_payload, separators=(",", ":"), ensure_ascii=False) + "\n"
                        return
                else:
                    emit_diag(
                        "stream_error",
                        session_id=session_id,
                        request_id=request_id,
                        endpoint="/api/chat",
                        model=current_stream_model,
                        chosen=chosen,
                        classifier=classifier_used,
                        error=str(e),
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


@app.get("/v1/models")
async def v1_models():
    ids = [PUBLIC_MODEL_NAME] + [cfg["model_name"] for cfg in MODEL_LIST]
    seen = set()
    data = []
    created = int(time.time())
    for mid in ids:
        if mid in seen:
            continue
        seen.add(mid)
        data.append({"id": mid, "object": "model", "created": created, "owned_by": "router"})
    return JSONResponse(content={"object": "list", "data": data})


@app.get("/v1/responses/{response_id}")
async def v1_responses_get(response_id: str):
    obj = _responses_store_get(response_id)
    if obj is None:
        return _openai_error("response not found", err_type="not_found", status_code=404)
    return JSONResponse(content=obj)


@app.post("/v1/responses")
async def v1_responses(req: OpenAIResponsesRequest, http_req: FastAPIRequest):
    messages = _responses_input_to_messages(req.input)
    if req.instructions:
        messages.insert(0, OllamaMessage(role="system", content=req.instructions))
    if not messages:
        return _openai_error("input must not be empty", err_type="invalid_request_error", status_code=400)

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
            if vt.function is None:
                continue
            v1_tools.append(OllamaTool(
                type=vt.type,
                function=OllamaToolFunction(
                    name=vt.function.name,
                    description=vt.function.description,
                    parameters=OllamaToolFunctionParameter(
                        type="object",
                        properties=vt.function.parameters.get("properties", {}) if isinstance(vt.function.parameters, dict) else None,
                        required=vt.function.parameters.get("required", []) if isinstance(vt.function.parameters, dict) else None,
                    ) if isinstance(vt.function.parameters, dict) else None,
                ),
            ))

    chat_req = OllamaChatRequest(
        model=req.model or PUBLIC_MODEL_NAME,
        messages=messages,
        stream=bool(req.stream),
        options=options or None,
        keep_alive=None,
        tools=v1_tools,
    )
    chat_resp = await api_chat(chat_req, http_req)

    response_id = f"resp_{uuid.uuid4().hex}"

    if req.stream:
        if not isinstance(chat_resp, StreamingResponse):
            return _openai_error("unexpected router stream response type")

        async def sse_stream():
            created_obj = {
                "id": response_id,
                "object": "response",
                "created_at": now_created_at(),
                "model": req.model or PUBLIC_MODEL_NAME,
                "status": "in_progress",
            }
            yield _sse_event("response.created", {"type": "response.created", "response": created_obj})
            yield _sse_event("response.in_progress", {"type": "response.in_progress", "response": created_obj})

            acc = ""
            buffer = ""
            final_model = req.model or PUBLIC_MODEL_NAME
            final_perf: Optional[Dict[str, Any]] = None
            item_id = f"msg_{response_id}"
            output_item_announced = False

            def _process_stream_obj(obj: Dict[str, Any]):
                nonlocal acc, final_model, final_perf, output_item_announced
                out_events: List[str] = []

                try:
                    final_model = obj.get("model", final_model)
                except Exception:
                    pass

                done = bool(obj.get("done", False))
                delta = _extract_text_from_obj(obj)

                if isinstance(delta, str) and delta:
                    if not output_item_announced:
                        output_item_announced = True
                        out_events.append(_sse_event(
                            "response.output_item.added",
                            {"type": "response.output_item.added", "response_id": response_id, "output_index": 0, "item": {"id": item_id, "type": "message", "role": "assistant", "content": []}},
                        ))
                        out_events.append(_sse_event(
                            "response.content_part.added",
                            {"type": "response.content_part.added", "response_id": response_id, "item_id": item_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": ""}},
                        ))

                    acc += delta
                    evt = {
                        "type": "response.output_text.delta",
                        "response_id": response_id,
                        "delta": delta,
                        "output_index": 0,
                        "content_index": 0,
                        "item_id": item_id,
                    }
                    out_events.append(_sse_event("response.output_text.delta", evt))

                if done:
                    perf = obj.get("x_router_perf")
                    if isinstance(perf, dict):
                        final_perf = perf

                return out_events

            body_iter = chat_resp.body_iterator.__aiter__()
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            body_iter.__anext__(),
                            timeout=ROUTER_STREAM_IDLE_TIMEOUT_SECONDS,
                        )
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        err = {
                            "type": "response.error",
                            "response_id": response_id,
                            "error": {
                                "message": f"stream idle timeout after {ROUTER_STREAM_IDLE_TIMEOUT_SECONDS:.0f}s",
                                "type": "timeout_error",
                            },
                        }
                        yield _sse_event("response.error", err)
                        yield "data: [DONE]\n\n"
                        return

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

            # Process any final unterminated NDJSON line.
            tail = buffer.strip()
            if tail:
                try:
                    tail_obj = json.loads(tail)
                    for evt_line in _process_stream_obj(tail_obj):
                        yield evt_line
                except Exception:
                    pass

            completed = {
                "id": response_id,
                "object": "response",
                "created_at": now_created_at(),
                "model": final_model,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": acc}],
                    }
                ],
                "output_text": acc,
            }
            if INCLUDE_X_ROUTER_PERF and isinstance(final_perf, dict):
                completed["x_router_perf"] = final_perf
            if isinstance(req.metadata, dict):
                completed["metadata"] = req.metadata

            _responses_store_put(completed)
            if output_item_announced:
                yield _sse_event(
                    "response.content_part.done",
                    {"type": "response.content_part.done", "response_id": response_id, "item_id": item_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": acc}},
                )
                yield _sse_event(
                    "response.output_item.done",
                    {"type": "response.output_item.done", "response_id": response_id, "output_index": 0, "item": {"id": item_id, "type": "message", "role": "assistant"}},
                )
            yield _sse_event(
                "response.output_text.done",
                {"type": "response.output_text.done", "response_id": response_id, "text": acc, "output_index": 0, "content_index": 0},
            )
            yield _sse_event("response.completed", {"type": "response.completed", "response": completed})
            yield "data: [DONE]\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(sse_stream(), media_type="text/event-stream", headers=headers)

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

    text = ""
    try:
        text = _extract_text_from_obj(data)
    except Exception:
        text = ""

    out: Dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": now_created_at(),
        "model": data.get("model", req.model or PUBLIC_MODEL_NAME),
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
        "output_text": text,
    }
    if INCLUDE_X_ROUTER_PERF and isinstance(data.get("x_router_perf"), dict):
        out["x_router_perf"] = data["x_router_perf"]
    if isinstance(req.metadata, dict):
        out["metadata"] = req.metadata

    _responses_store_put(out)

    return JSONResponse(status_code=chat_resp.status_code, content=out)
