"""Routing policy orchestration.

Implements the model selection decision flow:
1. Honor explicit client model override (if enabled)
2. Smart-model trigger phrase
3. Deterministic preclassification
4. LLM classifier (cached)
5. Complexity/long-context routing
6. Local backend selection
7. Context overflow escalation
8. Fallback after backend failure

The ``RouterService`` class wires together classifiers, backends, state,
and config into a single routing decision.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import OllamaMessage, RouteDecision
from app.transport import extract_choice_text

logger = logging.getLogger("ollama-router.routing")


def _canonical_model_alias(name: str) -> str:
    """Normalize cosmetic model-name differences for public alias matching."""
    raw = (name or "").strip().lower()
    if not raw:
        return ""
    parts = raw.split(":", 1)
    model = re.sub(r"[-_\s]+", "", parts[0])
    if len(parts) == 1:
        return model
    tag = re.sub(r"[-_\s]+", "", parts[1])
    return f"{model}:{tag}"


@dataclass
class RouterService:
    """Central routing orchestrator — pure logic, no I/O."""

    # Dependencies injected from the application layer
    config: Any  # RouterConfig from app.config
    token_counter: Any  # TokenCounter from app.tokens
    classifier_cache: Any  # ClassifierCache from app.classifiers
    health_store: Any  # BackendHealthStore from app.backends
    backend_selector: Any  # BackendSelector from app.backends
    state: Any  # RouterState from app.state
    emit_diag: Any = None  # Callable for diagnostic logging

    # ------------------------------------------------------------------
    # Context overflow escalation
    # ------------------------------------------------------------------

    def maybe_escalate_for_context(
        self,
        chosen: str,
        prompt_tokens: int,
    ) -> Tuple[str, Dict[str, Any]]:
        """Escalate to cloud model if prompt exceeds local context limits."""
        model_ctx_map = {}
        for m in self.config.models:
            model_ctx_map[m.name] = m.num_ctx

        default_ctx = self.config.default_model_ctx
        chosen_ctx = int(model_ctx_map.get(chosen, default_ctx))
        threshold = int(chosen_ctx * (1.0 - self.config.context_overflow_headroom_pct))

        info: Dict[str, Any] = {
            "prompt_tokens": int(prompt_tokens),
            "chosen": chosen,
            "chosen_ctx": int(chosen_ctx),
            "threshold": int(threshold),
            "headroom_pct": self.config.context_overflow_headroom_pct,
            "escalated": False,
            "final": chosen,
            "final_ctx": int(chosen_ctx),
            "final_expense": int(model_ctx_map.get(chosen, 0)),  # will be overridden
            "candidates": [],
        }

        if prompt_tokens <= threshold:
            return chosen, info

        # Local backends overflow to cloud
        local_models = self.config.local_backend_models
        cloud_model = self.config.cloud_model_name

        if chosen in local_models:
            expense_map = {m.name: m.expense_rank for m in self.config.models}
            ctx_map = {m.name: m.num_ctx for m in self.config.models}
            cloud_ctx = ctx_map.get(cloud_model, default_ctx)
            cloud_exp = expense_map.get(cloud_model, 999)
            info.update({
                "escalated": True,
                "final": cloud_model,
                "final_ctx": int(cloud_ctx),
                "final_expense": int(cloud_exp),
                "reason": "prompt_tokens_exceed_local_context",
                "candidates": [{"model": cloud_model, "expense": int(cloud_exp), "ctx": int(cloud_ctx)}],
            })
            return cloud_model, info

        info.update({"escalated": False, "overflow": True, "reason": "already_cloud_or_no_fallback"})
        return chosen, info

    # ------------------------------------------------------------------
    # Complexity / large-prompt detection
    # ------------------------------------------------------------------

    def looks_complex_or_large(
        self,
        messages: List[OllamaMessage],
        prompt_tokens: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Detect if prompt is complex or large enough to route to cloud."""
        from app.classifiers import aggregate_text_for_classification

        text = aggregate_text_for_classification(messages)
        t = text.lower()

        complex_keywords = [
            "architecture", "design doc", "formal proof", "prove", "derivation",
            "production-ready", "no placeholders", "strict", "exhaustive",
            "multi-step", "tradeoff", "risk analysis", "security review",
        ]

        from app.classifiers import _DIFF_PATTERN, _STACKTRACE_PATTERNS

        has_diff = _DIFF_PATTERN.search(text) is not None
        has_stacktrace = any(p.search(text) for p in _STACKTRACE_PATTERNS)
        has_complex_kw = any(k in t for k in complex_keywords)
        long_by_tokens = prompt_tokens >= self.config.large_prompt_tokens
        complex_by_tokens = prompt_tokens >= self.config.complex_prompt_tokens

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

    # ------------------------------------------------------------------
    # Normalize requested model name
    # ------------------------------------------------------------------

    def normalize_requested_model(self, requested: str) -> str:
        """If the client used the public model name, treat it as a router request."""
        if not requested:
            return "__router__"
        if requested == self.config.public_model_name:
            return "__router__"
        if _canonical_model_alias(requested) == _canonical_model_alias(self.config.public_model_name):
            return "__router__"
        if not getattr(self.config, "honor_client_model", False):
            known_models = {m.name for m in getattr(self.config, "models", [])}
            if requested not in known_models:
                return "__router__"
        return requested

    # ------------------------------------------------------------------
    # LLM-based classifier
    # ------------------------------------------------------------------

    async def classify_prompt(
        self,
        messages: List[OllamaMessage],
        transport: Any,
        *,
        session_id: str,
        request_id: str,
    ) -> Tuple[dict, int]:
        """Classify a prompt using the LLM classifier (cached).

        Calls the local model via transport.completion() with a structured
        JSON schema prompt.  Results are cached in ClassifierCache.
        Returns (classifier_dict, thinking_tokens).
        Falls back to deterministic defaults on failure.
        """
        from app.classifiers import (
            aggregate_text_for_classification,
            normalize_classifier_output,
        )

        start = time.perf_counter()

        # 1. Check cache
        cached = self.classifier_cache.get(messages)
        if cached is not None:
            cached_out = normalize_classifier_output(cached)
            if self.emit_diag:
                self.emit_diag(
                    "classifier_cache_hit",
                    session_id=session_id,
                    request_id=request_id,
                    duration=time.perf_counter() - start,
                    output=cached_out,
                    thinking_tokens=0,
                )
            return cached_out, 0

        # 2. Build classifier prompt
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
        prompts = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        # 3. Count prompt tokens
        cls_prompt_tokens = 0
        cls_completion_tokens = 0
        try:
            cls_prompt_tokens, _ = self.token_counter.count(
                system_prompt + "\n" + text, family="qwen", ctx_hint=32000,
            )
        except Exception:
            cls_prompt_tokens = max(1, int(len(text) / 3.6))

        # 4. Call transport
        parsed: dict = {}
        raw: str = ""
        try:
            resp = await transport.completion(
                model=self.config.local_backend_models[0] if self.config.local_backend_models else "local-qwen3.6-27b-a",
                messages=prompts,
                extra={"temperature": 0, "max_tokens": 250},
            )
            raw = extract_choice_text(resp)
            parsed = json.loads(raw)
            try:
                cls_completion_tokens, _ = self.token_counter.count(raw, family="qwen", ctx_hint=32000)
            except Exception:
                cls_completion_tokens = max(1, int(len(raw) / 3.6))
        except Exception as e:
            if self.emit_diag:
                self.emit_diag(
                    "classifier_error",
                    session_id=session_id,
                    request_id=request_id,
                    error=str(e),
                )
            parsed = {}
            raw = ""
            cls_completion_tokens = 0

        thinking_tokens = int(cls_prompt_tokens + cls_completion_tokens)
        result = normalize_classifier_output(parsed)

        logger.info(
            "classifier_output session_id=%s request_id=%s output=%s",
            session_id,
            request_id,
            json.dumps(result, separators=(",", ":"), ensure_ascii=False),
        )

        if self.emit_diag:
            self.emit_diag(
                "classifier",
                session_id=session_id,
                request_id=request_id,
                duration=time.perf_counter() - start,
                output=result,
                prompt_tokens=int(cls_prompt_tokens),
                completion_tokens=int(cls_completion_tokens),
                thinking_tokens=int(thinking_tokens),
                raw=raw,
            )

        # 5. Cache result
        self.classifier_cache.set(messages, result)
        return result, thinking_tokens

    # ------------------------------------------------------------------
    # Main routing decision
    # ------------------------------------------------------------------

    def choose_model(
        self,
        messages: List[OllamaMessage],
        *,
        session_id: str,
        request_id: str,
        prompt_tokens: int,
        stream: bool,
        llm_classifier: Any = None,
    ) -> Tuple[str, int, dict]:
        """Choose the best model for a request.

        Returns (model_name, thinking_tokens, classifier_info).
        The ``llm_classifier`` parameter is an optional (dict, int) tuple
        from ``classify_prompt()``; if None, deterministic routing only.
        """
        from app.classifiers import preclassify, has_smart_trigger

        t0 = time.perf_counter()

        def _diag(event: str, **kwargs: Any) -> None:
            if self.emit_diag:
                self.emit_diag(event, session_id=session_id, request_id=request_id, **kwargs)

        # 1. Smart-model trigger
        if has_smart_trigger(messages, trigger_phrase=self.config.smart_model_trigger_phrase):
            cls = {"domain": "general", "reason": "smart_trigger"}
            _diag("routing", chosen=self.config.cloud_model_name, classifier=cls, thinking_tokens=0)
            return self.config.cloud_model_name, 0, cls

        # 2. Deterministic preclassifier
        pre = preclassify(messages)
        if pre is not None and pre.get("domain") == "code":
            # Route code to local backend (will be selected below)
            _diag("routing_preclassify_hit", output=pre, thinking_tokens=0)

        # 3. LLM classifier (if available and preclassify didn't hit)
        thinking_tokens = 0
        if llm_classifier is not None and pre is None:
            # llm_classifier is a (dict, thinking_tokens) tuple from classify_prompt()
            if isinstance(llm_classifier, tuple) and len(llm_classifier) == 2:
                cls_result, cls_thinking = llm_classifier
                thinking_tokens = cls_thinking
                # Route to cloud if classifier demands high quality or specific domains
                if cls_result.get("requires_high_quality") or cls_result.get("domain") in ("math", "legal"):
                    cls = {
                        **cls_result,
                        "reason": "llm_classifier_to_cloud",
                    }
                    _diag("routing", chosen=self.config.cloud_model_name, classifier=cls, thinking_tokens=thinking_tokens)
                    return self.config.cloud_model_name, thinking_tokens, cls
                cls = {**cls_result, "reason": "llm_classifier_local"}
            else:
                cls = pre if pre is not None else {"domain": "general", "reason": "no_preclassify_hit"}
        else:
            cls = pre if pre is not None else {"domain": "general", "reason": "no_preclassify_hit"}

        # 4. Complexity / size routing
        is_complex, complexity_debug = self.looks_complex_or_large(messages, prompt_tokens)
        if is_complex:
            cls = {
                "domain": "general",
                "reason": "complex_or_large_to_cloud",
                "complexity_debug": complexity_debug,
            }
            _diag("routing", chosen=self.config.cloud_model_name, classifier=cls, thinking_tokens=0)
            return self.config.cloud_model_name, 0, cls

        # 5. Local backend selection
        local_models = self.config.local_backend_models
        cloud_model = self.config.cloud_model_name

        local_model, lb_debug = self.backend_selector.choose_local(
            stream=stream,
            local_models=local_models,
            cloud_model=cloud_model,
        )
        if local_model is None:
            cls = {
                "domain": "general",
                "reason": "local_overflow_to_cloud",
                "load_balancer": lb_debug,
                "complexity_debug": complexity_debug,
            }
            _diag("routing", chosen=cloud_model, classifier=cls, thinking_tokens=0)
            return cloud_model, 0, cls

        # Merge classifier output with backend selection info
        # Preserve llm_classifier reason if it was set, otherwise use default
        cls = {
            **cls,
            "reason": cls.get("reason") if cls.get("reason", "").startswith("llm_classifier") else "default_local_27b",
            "load_balancer": lb_debug,
            "complexity_debug": complexity_debug,
        }
        _diag("routing", chosen=local_model, classifier=cls, thinking_tokens=0)
        return local_model, 0, cls


__all__ = [
    "RouterService",
]
