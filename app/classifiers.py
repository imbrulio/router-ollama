"""Deterministic pre-classification and classifier output normalization.

The LLM-based classifier (``classify_prompt``) depends on a live LiteLLM
router and is therefore NOT implemented here — it belongs in
``app.routing`` where the router dependency is managed.  This module
provides all pure-logic classification helpers.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional

from app.schemas import OllamaMessage

# ---------------------------------------------------------------------------
# Immutable regex patterns (compiled once at import time)
# ---------------------------------------------------------------------------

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

# IMPORTANT: must NOT match Markdown headings — require prompt + a real command word.
_CLI_PROMPT_PATTERN = re.compile(
    r"(?m)(?:^|(?:USER|SYSTEM|TOOL):\s)(?:\$|#)\s+(sudo|apt|apt-get|dnf|yum|pacman|docker|kubectl|systemctl|git|"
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


# ---------------------------------------------------------------------------
# Classifier output normalization
# ---------------------------------------------------------------------------

_CLASSIFIER_DEFAULTS: Dict[str, Any] = {
    "difficulty": "normal",
    "domain": "general",
    "subdomain": "other",
    "task": "explain",
    "length_class": "medium",
    "requires_long_context": False,
    "requires_high_quality": False,
    "needs_strictness": False,
}


def normalize_classifier_output(data: dict) -> dict:
    """Fill in missing classifier fields with defaults."""
    if not isinstance(data, dict):
        return dict(_CLASSIFIER_DEFAULTS)
    result = dict(_CLASSIFIER_DEFAULTS)
    result.update(data)
    return result


# ---------------------------------------------------------------------------
# Text aggregation
# ---------------------------------------------------------------------------

def aggregate_text_for_classification(messages: List[OllamaMessage]) -> str:
    """Join system/user/tool message content for classification."""
    return "\n\n".join(
        f"{m.role.upper()}: {m.content}"
        for m in messages
        if m.role in ("system", "user", "tool")
    )


# ---------------------------------------------------------------------------
# Deterministic pre-classifier
# ---------------------------------------------------------------------------

def preclassify(messages: List[OllamaMessage]) -> Optional[dict]:
    """Attempt to classify without calling an LLM.

    Returns a classifier-style dict on confident hits, or None.
    """
    text = aggregate_text_for_classification(messages)
    if not text:
        return None

    t = text.lower()

    # --- High-confidence code signals ------------------------------------------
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

    # --- Medium-confidence signals ---------------------------------------------
    has_fence = "```" in text
    has_cli = _CLI_PROMPT_PATTERN.search(text) is not None
    has_file_ext = any(ext in t for ext in _FILE_EXTENSIONS)
    has_code_tokens = _CODE_KEYWORDS.search(text) is not None

    # Narrow intent words to avoid legal false positives
    intent_kw = any(
        k in t for k in [
            "debug", "refactor", "stack trace", "compile", "compiler error",
            "runtime error", "segfault", "traceback", "exception",
            "unit test", "pytest", "npm test", "go test",
        ]
    )

    # Legal negative prior
    has_legal_markers = _LEGAL_MARKERS.search(text) is not None

    # Corroboration scoring
    score = 0
    score += 2 if has_cli else 0
    score += 2 if has_file_ext else 0
    score += 1 if has_fence else 0
    score += 1 if has_code_tokens else 0
    score += 1 if intent_kw else 0

    if has_legal_markers:
        score -= 3

    if score < 3:
        return None

    # Map to subdomain / task
    subdomain = "other"
    task = "write"
    needs_strictness = False

    if has_cli or any(k in t for k in ("docker", "kubectl", "systemctl", "terraform", "helm", "ansible")):
        subdomain = "devops"
        task = "debug"
    elif has_file_ext:
        for ext, sub, tsk in [
            (".py", "python", "debug"),
            (".js", "js", "debug"),
            (".sql", "sql", "debug"),
            (".go", "other", "debug"),
            (".rs", "other", "debug"),
        ]:
            if ext in t:
                subdomain = sub
                task = tsk
                break

    if has_stacktrace or has_diff:
        task = "debug"
    elif intent_kw:
        task = "debug"

    needs_strictness = score >= 5 or bool(has_stacktrace or has_diff)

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


# ---------------------------------------------------------------------------
# Trigger phrase detection
# ---------------------------------------------------------------------------

def has_gemini_trigger(messages: List[OllamaMessage]) -> bool:
    """Return True if any message contains the long-context trigger phrase."""
    trigger = "large context non-confidential"
    return any(trigger in (m.content or "").lower() for m in messages)


def has_smart_trigger(messages: List[OllamaMessage], *, trigger_phrase: str = "use the smart model") -> bool:
    """Return True if any message contains the smart-model trigger phrase."""
    return any(trigger_phrase in (m.content or "").lower() for m in messages)


# ---------------------------------------------------------------------------
# Classifier cache
# ---------------------------------------------------------------------------

import threading
import time
from collections import OrderedDict


class ClassifierCache:
    """LRU cache with TTL for classifier results."""

    def __init__(self, *, ttl_seconds: int = 120, max_entries: int = 4096, enabled: bool = True):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.enabled = enabled
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def _make_key(self, messages: List[OllamaMessage]) -> str:
        txt = aggregate_text_for_classification(messages)
        raw = f"v2|{txt}"
        return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()

    def get(self, messages: List[OllamaMessage]) -> Optional[dict]:
        """Return cached classifier output or None."""
        if not self.enabled:
            return None
        key = self._make_key(messages)
        now = time.time()
        with self._lock:
            item = self._cache.get(key)
            if item is None:
                return None
            if now > float(item.get("expires_at", 0.0)):
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return item.get("output")

    def set(self, messages: List[OllamaMessage], output: dict) -> None:
        """Store classifier output in the cache."""
        if not self.enabled:
            return
        key = self._make_key(messages)
        now = time.time()
        with self._lock:
            self._cache[key] = {
                "output": output,
                "expires_at": now + self.ttl_seconds,
                "created_at": now,
            }
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


__all__ = [
    "normalize_classifier_output",
    "aggregate_text_for_classification",
    "preclassify",
    "has_gemini_trigger",
    "has_smart_trigger",
    "ClassifierCache",
]

