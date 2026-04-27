"""Configuration loading and model registry definitions.

All environment variables and runtime configuration are centralised here.
Other modules import from this module rather than reading os.environ directly.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_ollama_api_base(raw: str) -> str:
    """LiteLLM ollama/... provider expects native Ollama API base, not /v1."""
    base = (raw or "").strip().rstrip("/")
    if base.endswith("/v1"):
        return base[:-3]
    return base


def _env_bool(key: str, default: str = "0") -> bool:
    return os.getenv(key, default).strip() == "1"


def _env_int(key: str, default: int = 0) -> int:
    return int(os.getenv(key, str(default)))


def _env_float(key: str, default: float = 0.0) -> float:
    return float(os.getenv(key, str(default)))


# ---------------------------------------------------------------------------
# Model entry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelEntry:
    """A single model in the routing registry."""
    name: str          # internal name, e.g. "local-qwen3.6-27b-a"
    tag: str           # ollama tag, e.g. "qwen3.6:27b"
    api_base: str      # ollama-native base URL
    expense_rank: int  # lower = cheaper; used for routing preference
    num_ctx: int       # context window size


# ---------------------------------------------------------------------------
# Main configuration
# ---------------------------------------------------------------------------

@dataclass
class RouterConfig:
    """All router configuration loaded from environment variables."""

    # -- Public identity -------------------------------------------------------
    public_model_name: str = os.getenv("ROUTER_PUBLIC_MODEL_NAME", "Imbrulo_Equilibrato:latest")

    # -- Upstream Ollama -------------------------------------------------------
    upstream_ollama_base_url: str = os.getenv("UPSTREAM_OLLAMA_BASE_URL", "http://localhost:11434")
    upstream_http_timeout: float = _env_float("UPSTREAM_HTTP_TIMEOUT_SECONDS", 2.0)
    ollama_version_fallback: str = os.getenv("OLLAMA_VERSION_FALLBACK", "0.0.0")

    # -- Host info --------------------------------------------------------------
    hostname: str = socket.gethostname()

    # -- Feature knobs ----------------------------------------------------------
    include_x_router_perf: bool = _env_bool("ROUTER_INCLUDE_X_ROUTER_PERF", "1")
    honor_client_model: bool = _env_bool("ROUTER_HONOR_CLIENT_MODEL", "0")
    native_ollama_tools_nonstream_enabled: bool = _env_bool(
        "ROUTER_NATIVE_OLLAMA_TOOLS_NONSTREAM_ENABLED",
        "1",
    )
    native_ollama_tools_stream_enabled: bool = _env_bool(
        "ROUTER_NATIVE_OLLAMA_TOOLS_STREAM_ENABLED",
        "1",
    )

    # -- Model registry ---------------------------------------------------------
    models: List[ModelEntry] = field(default_factory=list)
    local_backend_models: List[str] = field(default_factory=list)
    cloud_model_name: str = ""

    # -- Routing knobs ----------------------------------------------------------
    smart_model_trigger_phrase: str = os.getenv("ROUTER_SMART_MODEL_TRIGGER_PHRASE", "use the smart model").strip().lower()
    complex_prompt_tokens: int = _env_int("ROUTER_COMPLEX_PROMPT_TOKENS", 128000)
    large_prompt_tokens: int = _env_int("ROUTER_LARGE_PROMPT_TOKENS", 200000)
    model_timeout_seconds: float = _env_float("ROUTER_MODEL_TIMEOUT_SECONDS", 180.0)
    stream_idle_timeout: float = _env_float("ROUTER_STREAM_IDLE_TIMEOUT_SECONDS", 30.0)
    local_nonstream_timeout: float = _env_float("ROUTER_LOCAL_NONSTREAM_TIMEOUT_SECONDS", 60.0)
    local_stream_timeout: float = _env_float("ROUTER_LOCAL_STREAM_TIMEOUT_SECONDS", 180.0)
    local_wait_timeout_before_cloud: float = _env_float("ROUTER_LOCAL_WAIT_TIMEOUT_BEFORE_CLOUD_SECONDS", 30.0)
    local_requeue_timeout_after_cloud_failure: float = _env_float(
        "ROUTER_LOCAL_REQUEUE_TIMEOUT_AFTER_CLOUD_FAILURE_SECONDS",
        300.0,
    )
    cloud_nonstream_timeout: float = _env_float("ROUTER_CLOUD_NONSTREAM_TIMEOUT_SECONDS", 180.0)
    cloud_stream_timeout: float = _env_float("ROUTER_CLOUD_STREAM_TIMEOUT_SECONDS", 180.0)
    cloud_failure_requeue_to_local_enabled: bool = _env_bool(
        "ROUTER_CLOUD_FAILURE_REQUEUE_TO_LOCAL_ENABLED",
        "1",
    )
    active_threshold: int = _env_int("ROUTER_ACTIVE_THRESHOLD", 2)
    enforce_active_threshold: bool = _env_bool("ROUTER_ENFORCE_ACTIVE_THRESHOLD", "0")
    load_balance_strategy: str = os.getenv("ROUTER_LOAD_BALANCE_STRATEGY", "least_active").strip().lower()

    # -- Backend health ---------------------------------------------------------
    backend_failure_threshold: int = _env_int("ROUTER_BACKEND_FAILURE_THRESHOLD", 1)
    backend_failure_cooldown: float = _env_float("ROUTER_BACKEND_FAILURE_COOLDOWN_SECONDS", 300.0)
    backend_probe_timeout: float = _env_float("ROUTER_BACKEND_PROBE_TIMEOUT_SECONDS", 8.0)
    backend_probe_path: str = os.getenv("ROUTER_BACKEND_PROBE_PATH", "/api/version").strip() or "/api/version"
    backend_coldstart_probe: bool = _env_bool("ROUTER_BACKEND_COLDSTART_PROBE_ENABLED", "1")
    backend_generation_failures_affect_health: bool = _env_bool(
        "ROUTER_BACKEND_GENERATION_FAILURES_AFFECT_HEALTH",
        "0",
    )

    # -- Classifier cache --------------------------------------------------------
    classifier_enabled: bool = _env_bool("ROUTER_CLASSIFIER_ENABLED", "0")
    classifier_cache_enabled: bool = _env_bool("ROUTER_CLASSIFIER_CACHE_ENABLED", "1")
    classifier_cache_ttl: int = _env_int("ROUTER_CLASSIFIER_CACHE_TTL_SECONDS", 120)
    classifier_cache_max: int = _env_int("ROUTER_CLASSIFIER_CACHE_MAX_ENTRIES", 4096)

    # -- Token counting ---------------------------------------------------------
    token_count_high_cost_enabled: bool = _env_bool("ROUTER_TOKEN_COUNT_HIGH_COST_ENABLED", "1")
    chars_per_token_qwen: float = _env_float("ROUTER_CHARS_PER_TOKEN_QWEN", 3.6)
    chars_per_token_gptoss: float = _env_float("ROUTER_CHARS_PER_TOKEN_GPTOSS", 3.9)
    token_hf_trigger_pct_ctx: float = _env_float("ROUTER_TOKEN_COUNT_HF_TRIGGER_PCT_CTX", 0.55)
    token_hf_trigger_min_tokens: int = _env_int("ROUTER_TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS", 6000)
    hf_tokenizer_qwen: str = os.getenv("ROUTER_HF_TOKENIZER_QWEN", "").strip()
    hf_tokenizer_gptoss: str = os.getenv("ROUTER_HF_TOKENIZER_GPTOSS", "").strip()
    hf_tokenizer_local_only: bool = _env_bool("ROUTER_HF_TOKENIZER_LOCAL_ONLY", "1")

    # -- Context overflow -------------------------------------------------------
    context_overflow_headroom_pct: float = _env_float("ROUTER_CTX_OVERFLOW_HEADROOM_PCT", 0.2)
    default_model_ctx: int = _env_int("ROUTER_DEFAULT_MODEL_CTX", 8192)

    # -- Truncation -------------------------------------------------------------
    truncate_enabled: bool = _env_bool("ROUTER_TRUNCATE_ENABLED", "1")
    truncate_target_ctx: int = _env_int("ROUTER_TRUNCATE_TARGET_CTX", 0)
    truncate_margin_tokens: int = _env_int("ROUTER_TRUNCATE_MARGIN_TOKENS", 2000)
    truncate_tail_tokens: int = _env_int("ROUTER_TRUNCATE_TAIL_TOKENS", 18000)
    truncate_use_summary: bool = _env_bool("ROUTER_TRUNCATE_USE_SUMMARY", "1")
    truncate_summary_tokens: int = _env_int("ROUTER_TRUNCATE_SUMMARY_TOKENS", 1200)
    truncate_clip_head_chars: int = _env_int("ROUTER_TRUNCATE_CLIP_HEAD_CHARS", 12000)
    truncate_clip_tail_chars: int = _env_int("ROUTER_TRUNCATE_CLIP_TAIL_CHARS", 12000)
    truncate_clip_marker: str = os.getenv("ROUTER_TRUNCATE_CLIP_MARKER", "\n...[truncated for context limit]...\n")

    # -- Metrics / diagnostics ---------------------------------------------------
    diag_log_dir: str = os.getenv("ROUTER_DIAG_LOG_DIR", "/var/log/imbrulo")
    diag_log_file: str = os.getenv("ROUTER_DIAG_LOG_FILE", "router.json")
    metrics_db_enabled: bool = _env_bool("ROUTER_METRICS_DB_ENABLED", "1")
    metrics_db_path: str = os.getenv(
        "ROUTER_METRICS_DB_PATH",
        os.path.join(os.getenv("ROUTER_DIAG_LOG_DIR", "/var/log/imbrulo"), "router_metrics.sqlite"),
    )
    metrics_db_timeout: float = _env_float("ROUTER_METRICS_DB_TIMEOUT_SECONDS", 1.5)

    # -- PS (active models) expiry ----------------------------------------------
    ps_expires_after_seconds: int = _env_int("ROUTER_PS_EXPIRES_AFTER_SECONDS", 300)

    # -- LiteLLM retries --------------------------------------------------------
    litellm_num_retries: int = _env_int("ROUTER_LITELLM_NUM_RETRIES", 0)
    transport_mode: str = os.getenv("ROUTER_TRANSPORT_MODE", "auto").strip().lower()


def _build_default_models() -> Tuple[List[ModelEntry], List[str], str]:
    """Build the default model list from environment variables."""
    model_a = ModelEntry(
        name=os.getenv("ROUTER_MODEL_A_NAME", "local-qwen3.6-27b-a"),
        tag=os.getenv("ROUTER_MODEL_A_TAG", "qwen3.6:27b"),
        api_base=_normalize_ollama_api_base(os.getenv("ROUTER_MODEL_A_API_BASE", "http://192.168.2.10:11434")),
        expense_rank=10,
        num_ctx=int(os.getenv("ROUTER_MODEL_A_NUM_CTX", "120000")),
    )
    model_b = ModelEntry(
        name=os.getenv("ROUTER_MODEL_B_NAME", "local-qwen3.6-27b-b"),
        tag=os.getenv("ROUTER_MODEL_B_TAG", "qwen3.6:27b"),
        api_base=_normalize_ollama_api_base(os.getenv("ROUTER_MODEL_B_API_BASE", "http://192.168.2.20:11434")),
        expense_rank=11,
        num_ctx=int(os.getenv("ROUTER_MODEL_B_NUM_CTX", "120000")),
    )
    default_cloud_base = model_b.api_base
    model_cloud = ModelEntry(
        name=os.getenv("ROUTER_MODEL_CLOUD_NAME", "cloud-model"),
        tag=os.getenv("ROUTER_MODEL_CLOUD_TAG", "glm-5.1:cloud"),
        api_base=_normalize_ollama_api_base(os.getenv("ROUTER_MODEL_CLOUD_API_BASE", default_cloud_base)),
        expense_rank=999,
        num_ctx=int(os.getenv("ROUTER_MODEL_CLOUD_NUM_CTX", "120000")),
    )
    models = [model_a, model_b, model_cloud]
    local_names = [model_a.name, model_b.name]
    cloud_name = model_cloud.name
    return models, local_names, cloud_name


def load_config() -> RouterConfig:
    """Create a RouterConfig with all defaults and env-var overrides applied."""
    cfg = RouterConfig()
    models, local_names, cloud_name = _build_default_models()
    cfg.models = models
    cfg.local_backend_models = local_names
    cfg.cloud_model_name = cloud_name
    return cfg


# ---------------------------------------------------------------------------
# Derived lookups (computed from config, not env vars)
# ---------------------------------------------------------------------------

def model_ctx_map(cfg: RouterConfig) -> Dict[str, int]:
    return {m.name: m.num_ctx for m in cfg.models}


def model_expense_map(cfg: RouterConfig) -> Dict[str, int]:
    return {m.name: m.expense_rank for m in cfg.models}


def model_api_base_map(cfg: RouterConfig) -> Dict[str, str]:
    return {m.name: m.api_base for m in cfg.models}


def model_provider_tag_map(cfg: RouterConfig) -> Dict[str, str]:
    return {m.name: m.tag for m in cfg.models}


def public_context_length(cfg: RouterConfig) -> int:
    ctx = model_ctx_map(cfg)
    return max(ctx.values()) if ctx else cfg.default_model_ctx


__all__ = [
    "ModelEntry",
    "RouterConfig",
    "load_config",
    "model_ctx_map",
    "model_expense_map",
    "model_api_base_map",
    "model_provider_tag_map",
    "public_context_length",
    "_normalize_ollama_api_base",
]
