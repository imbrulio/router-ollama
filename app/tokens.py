"""Token counting with cheap estimation and optional high-cost HF tokenization.

The public API is the ``TokenCounter`` class.  A module-level
``default_counter`` instance is provided for backward-compat convenience.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("ollama-router.tokens")

# ---------------------------------------------------------------------------
# Default configuration (env-var overridable)
# ---------------------------------------------------------------------------

_CHARS_PER_TOKEN_QWEN = float(os.getenv("ROUTER_CHARS_PER_TOKEN_QWEN", "3.6"))
_CHARS_PER_TOKEN_GPTOSS = float(os.getenv("ROUTER_CHARS_PER_TOKEN_GPTOSS", "3.9"))
_HF_TRIGGER_PCT_CTX = float(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_PCT_CTX", "0.55"))
_HF_TRIGGER_MIN_TOKENS = int(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS", "6000"))
_CACHE_MAX = max(100, int(os.getenv("ROUTER_TOKEN_COUNT_CACHE_MAX", "4096")))


def _load_hf_tokenizer(model_id: str, *, local_only: bool = True):
    """Load an HF tokenizer lazily.  Returns None on any failure."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
            local_files_only=local_only,
        )
    except Exception as exc:
        logger.warning("HF tokenizer load failed model_id=%s local_only=%s err=%s", model_id, local_only, exc)
        return None


class TokenCounter:
    """Stateful token counter with LRU cache and optional HF tokenization."""

    def __init__(
        self,
        *,
        high_cost_enabled: bool = True,
        chars_per_token_qwen: float = _CHARS_PER_TOKEN_QWEN,
        chars_per_token_gptoss: float = _CHARS_PER_TOKEN_GPTOSS,
        hf_trigger_pct_ctx: float = _HF_TRIGGER_PCT_CTX,
        hf_trigger_min_tokens: int = _HF_TRIGGER_MIN_TOKENS,
        hf_tokenizer_qwen: str = "",
        hf_tokenizer_gptoss: str = "",
        hf_local_only: bool = True,
        cache_max: int = _CACHE_MAX,
    ):
        self.high_cost_enabled = high_cost_enabled
        self.chars_per_token_qwen = chars_per_token_qwen
        self.chars_per_token_gptoss = chars_per_token_gptoss
        self.hf_trigger_pct_ctx = hf_trigger_pct_ctx
        self.hf_trigger_min_tokens = hf_trigger_min_tokens
        self.hf_tokenizer_qwen = hf_tokenizer_qwen
        self.hf_tokenizer_gptoss = hf_tokenizer_gptoss
        self.hf_local_only = hf_local_only
        self.cache_max = cache_max

        self._cache: OrderedDict[str, Tuple[int, Dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self._hf_tok_qwen = None
        self._hf_tok_gptoss = None
        self._hf_loaded = False

    # ------------------------------------------------------------------
    # HF tokenizer lazy init
    # ------------------------------------------------------------------

    def _ensure_hf_tokenizers(self) -> None:
        if self._hf_loaded:
            return
        self._hf_loaded = True
        if self.high_cost_enabled and self.hf_tokenizer_qwen and self._hf_tok_qwen is None:
            self._hf_tok_qwen = _load_hf_tokenizer(self.hf_tokenizer_qwen, local_only=self.hf_local_only)
            if self._hf_tok_qwen is not None:
                logger.info("HF tokenizer enabled family=qwen model_id=%s", self.hf_tokenizer_qwen)
        if self.high_cost_enabled and self.hf_tokenizer_gptoss and self._hf_tok_gptoss is None:
            self._hf_tok_gptoss = _load_hf_tokenizer(self.hf_tokenizer_gptoss, local_only=self.hf_local_only)
            if self._hf_tok_gptoss is not None:
                logger.info("HF tokenizer enabled family=gptoss model_id=%s", self.hf_tokenizer_gptoss)

    # ------------------------------------------------------------------
    # Cheap estimation
    # ------------------------------------------------------------------

    def cheap_estimate(self, text: str, *, family: str) -> int:
        """Fast character-based token estimate."""
        if not text:
            return 1
        cpt = self.chars_per_token_qwen if family == "qwen" else self.chars_per_token_gptoss
        return max(1, int((len(text) / max(1e-6, cpt)) + 0.999))

    # ------------------------------------------------------------------
    # High-cost HF tokenization
    # ------------------------------------------------------------------

    def hf_count(self, text: str, *, family: str) -> Optional[int]:
        """Accurate tokenization via HuggingFace tokenizer, or None if unavailable."""
        if not self.high_cost_enabled:
            return None
        self._ensure_hf_tokenizers()
        tok = self._hf_tok_qwen if family == "qwen" else self._hf_tok_gptoss
        if tok is None:
            return None
        try:
            return max(1, len(tok.encode(text)))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_get(self, key: str) -> Optional[Tuple[int, Dict[str, Any]]]:
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                return None
            self._cache.move_to_end(key)
            return cached

    def _cache_set(self, key: str, tokens: int, debug: Dict[str, Any]) -> None:
        with self._lock:
            self._cache[key] = (tokens, dict(debug))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_max:
                self._cache.popitem(last=False)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def count(self, text: str, *, family: str, ctx_hint: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Count tokens, using cache + escalation from cheap to HF as needed.

        Returns (token_count, debug_info_dict).
        """
        ctx_part = int(ctx_hint or 0)
        if len(text) <= 256:
            text_key = text
        else:
            text_key = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        cache_key = f"{family}|{ctx_part}|{text_key}"

        cached = self._cache_get(cache_key)
        if cached is not None:
            tokens, dbg = cached
            out_dbg = dict(dbg)
            out_dbg["cache_hit"] = True
            return int(tokens), out_dbg

        est = self.cheap_estimate(text, family=family)
        debug: Dict[str, Any] = {
            "family": family,
            "used_high_cost": False,
            "est_tokens": int(est),
            "final_tokens": int(est),
            "trigger_reason": "none",
            "cache_hit": False,
        }

        if not self.high_cost_enabled:
            debug["trigger_reason"] = "high_cost_disabled"
            self._cache_set(cache_key, est, debug)
            return est, debug

        trigger_by_min = est >= self.hf_trigger_min_tokens
        trigger_by_ctx = False
        if ctx_hint and ctx_hint > 0:
            trigger_by_ctx = est >= int(ctx_hint * self.hf_trigger_pct_ctx)

        if not (trigger_by_min or trigger_by_ctx):
            debug["trigger_reason"] = "below_threshold"
            self._cache_set(cache_key, est, debug)
            return est, debug

        debug["trigger_reason"] = "min_tokens" if trigger_by_min else "pct_ctx"

        exact = self.hf_count(text, family=family)
        if exact is None:
            debug["trigger_reason"] = debug["trigger_reason"] + "|hf_unavailable"
            self._cache_set(cache_key, est, debug)
            return est, debug

        debug["used_high_cost"] = True
        debug["final_tokens"] = int(exact)
        self._cache_set(cache_key, int(exact), debug)
        return int(exact), debug

    def clear_cache(self) -> None:
        """Clear the token count cache (useful for tests)."""
        with self._lock:
            self._cache.clear()


def family_for_internal_model(model_name: str) -> str:
    """Return the tokenizer family for a given internal model name."""
    if "gpt-oss" in (model_name or ""):
        return "gptoss"
    return "qwen"


# ---------------------------------------------------------------------------
# Module-level default instance (lazy-loaded from env vars)
# ---------------------------------------------------------------------------

_default_counter: Optional[TokenCounter] = None
_default_counter_lock = threading.Lock()


def default_counter() -> TokenCounter:
    """Return the process-wide default TokenCounter."""
    global _default_counter
    if _default_counter is None:
        with _default_counter_lock:
            if _default_counter is None:
                _default_counter = TokenCounter(
                    high_cost_enabled=os.getenv("ROUTER_TOKEN_COUNT_HIGH_COST_ENABLED", "1") == "1",
                    chars_per_token_qwen=float(os.getenv("ROUTER_CHARS_PER_TOKEN_QWEN", "3.6")),
                    chars_per_token_gptoss=float(os.getenv("ROUTER_CHARS_PER_TOKEN_GPTOSS", "3.9")),
                    hf_trigger_pct_ctx=float(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_PCT_CTX", "0.55")),
                    hf_trigger_min_tokens=int(os.getenv("ROUTER_TOKEN_COUNT_HF_TRIGGER_MIN_TOKENS", "6000")),
                    hf_tokenizer_qwen=os.getenv("ROUTER_HF_TOKENIZER_QWEN", "").strip(),
                    hf_tokenizer_gptoss=os.getenv("ROUTER_HF_TOKENIZER_GPTOSS", "").strip(),
                    hf_local_only=os.getenv("ROUTER_HF_TOKENIZER_LOCAL_ONLY", "1") == "1",
                    cache_max=max(100, int(os.getenv("ROUTER_TOKEN_COUNT_CACHE_MAX", "4096"))),
                )
    return _default_counter


# Convenience module-level functions that delegate to the default counter

def cheap_token_estimate(text: str, *, family: str) -> int:
    return default_counter().cheap_estimate(text, family=family)


def count_tokens_smart(text: str, *, family: str, ctx_hint: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    return default_counter().count(text, family=family, ctx_hint=ctx_hint)


__all__ = [
    "TokenCounter",
    "family_for_internal_model",
    "cheap_token_estimate",
    "count_tokens_smart",
    "default_counter",
    "_load_hf_tokenizer",
]
