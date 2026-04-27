"""Context truncation and summarization.

Truncates messages to fit within a token budget, preserving system messages
and the most recent conversation tail, with optional summarization of
dropped history.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.schemas import OllamaMessage

logger = logging.getLogger("ollama-router.truncation")


def _shutdown_executor(pool: Any, *, wait: bool, cancel_futures: bool = False) -> None:
    """Shut down a ThreadPoolExecutor across Python versions."""
    if pool is None:
        return
    try:
        if cancel_futures:
            pool.shutdown(wait=wait, cancel_futures=True)
        else:
            pool.shutdown(wait=wait)
    except TypeError:
        pool.shutdown(wait=wait)


@dataclass
class TruncationConfig:
    """All truncation tuning knobs with env-var-style defaults."""

    enabled: bool = True
    target_ctx: int = 0  # 0 means use model's ctx
    margin_tokens: int = 2000
    tail_tokens: int = 18000
    use_summary: bool = True
    summary_tokens: int = 1200
    clip_head_chars: int = 12000
    clip_tail_chars: int = 12000
    clip_marker: str = "\n...[truncated for context limit]...\n"


@dataclass
class TruncationResult:
    """Result from a truncation operation."""
    messages: List[OllamaMessage]
    debug: Dict[str, Any]


class Truncator:
    """Performs context truncation with optional summarization."""

    def __init__(
        self,
        config: TruncationConfig = None,
        token_counter: Optional[Any] = None,
        summarizer: Optional[Callable[[List[OllamaMessage], int], Optional[str]]] = None,
    ):
        self.config = config or TruncationConfig()
        self._token_counter = token_counter
        self._summarizer = summarizer

    def _count_tokens(self, text: str, *, family: str = "qwen", ctx_hint: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Count tokens using the configured counter, falling back to a cheap estimate."""
        if self._token_counter is not None:
            return self._token_counter.count(text, family=family, ctx_hint=ctx_hint)
        # Cheap fallback: ~3.6 chars per token
        est = max(1, int((len(text) / 3.6) + 0.999))
        return est, {"family": family, "est_tokens": est, "final_tokens": est, "cache_hit": False}

    def _msg_token_est(self, m: OllamaMessage) -> int:
        t, _ = self._count_tokens(f"{m.role.upper()}: {m.content}", family="qwen")
        return t + 2

    @staticmethod
    def clip_content(text: str, *, head_chars: int = 12000, tail_chars: int = 12000, marker: str = "\n...[truncated for context limit]...\n") -> str:
        """Clip long text to head_chars + marker + tail_chars."""
        if not isinstance(text, str):
            return ""
        if head_chars <= 0 or tail_chars <= 0:
            return text
        if len(text) <= (head_chars + tail_chars + len(marker)):
            return text
        return text[:head_chars] + marker + text[-tail_chars:]

    def truncate(
        self,
        messages: List[OllamaMessage],
        *,
        budget_tokens: int,
        tail_tokens: int,
        summary_tokens: int = 1200,
        session_id: str = "",
        request_id: str = "",
    ) -> Tuple[List[OllamaMessage], Dict[str, Any]]:
        """Truncate messages to fit within budget_tokens.

        Returns (truncated_messages, debug_dict).
        """
        if not self.config.enabled:
            return messages, {
                "truncated": False,
                "reason": "disabled",
                "budget_tokens": int(budget_tokens),
                "raw_messages": len(messages),
                "final_messages": len(messages),
            }

        cfg = self.config

        # Separate system messages
        system_msgs = [m for m in messages if m.role == "system"]
        non_system = [m for m in messages if m.role != "system"]

        # Build tail
        tail: List[OllamaMessage] = []
        tail_tok = 0
        for m in reversed(non_system):
            t = self._msg_token_est(m)
            if not tail and t > tail_tokens:
                m = OllamaMessage(
                    role=m.role,
                    content=self.clip_content(m.content, head_chars=cfg.clip_head_chars, tail_chars=cfg.clip_tail_chars, marker=cfg.clip_marker),
                    tool_calls=m.tool_calls,
                    tool_call_id=m.tool_call_id,
                )
                t = self._msg_token_est(m)
            if tail and (tail_tok + t) > tail_tokens:
                break
            tail.insert(0, m)
            tail_tok += t

        sys_tok = sum(self._msg_token_est(m) for m in system_msgs)
        base_tok_est = sys_tok + tail_tok

        if base_tok_est <= budget_tokens:
            out = system_msgs + tail
            out_text = self._messages_to_text(out)
            out_tok, _ = self._count_tokens(out_text, family="qwen", ctx_hint=budget_tokens)
            return out, {
                "truncated": False,
                "budget_tokens": int(budget_tokens),
                "raw_messages": len(messages),
                "final_messages": len(out),
                "raw_tokens_est": int(base_tok_est),
                "final_tokens": int(out_tok),
            }

        # Keep only the last system message
        kept_system = system_msgs[-1:] if system_msgs else []
        sys_tok = sum(self._msg_token_est(m) for m in kept_system)
        base_tok_est = sys_tok + tail_tok

        # Drop from head of tail if still over budget
        dropped_from_tail = 0
        while tail and base_tok_est > budget_tokens:
            drop_m = tail.pop(0)
            tail_tok = max(0, tail_tok - self._msg_token_est(drop_m))
            dropped_from_tail += 1
            base_tok_est = sys_tok + tail_tok

        # Summarize dropped history if enabled
        tail_len = len(tail)
        dropped_history = non_system[: max(0, len(non_system) - tail_len)]
        use_summary = cfg.use_summary and self._summarizer is not None

        summary_msg: Optional[OllamaMessage] = None
        used_summary = False
        if use_summary and dropped_history:
            summary_text = self._summarizer(dropped_history, summary_tokens)
            if summary_text:
                summary_msg = OllamaMessage(
                    role="system",
                    content=f"Conversation summary (auto-generated due to context limit):\n{summary_text}",
                )
                used_summary = True

        out: List[OllamaMessage] = kept_system + ([summary_msg] if summary_msg else []) + tail
        out_text = self._messages_to_text(out)
        out_tok, _ = self._count_tokens(out_text, family="qwen", ctx_hint=budget_tokens)

        # If summary pushed us over, drop it
        if used_summary and out_tok > budget_tokens:
            out = kept_system + tail
            used_summary = False
            out_text = self._messages_to_text(out)
            out_tok, _ = self._count_tokens(out_text, family="qwen", ctx_hint=budget_tokens)

        # Clip messages that are still too long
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
                content=self.clip_content(m.content, head_chars=cfg.clip_head_chars, tail_chars=cfg.clip_tail_chars, marker=cfg.clip_marker),
                tool_calls=m.tool_calls,
                tool_call_id=m.tool_call_id,
            )
            out[idx] = new_m
            clipped_messages += 1
            out_text = self._messages_to_text(out)
            new_tok, _ = self._count_tokens(out_text, family="qwen", ctx_hint=budget_tokens)
            if new_tok >= out_tok:
                out.pop(idx)
                out_text = self._messages_to_text(out)
                new_tok, _ = self._count_tokens(out_text, family="qwen", ctx_hint=budget_tokens)
            out_tok = new_tok

        return out, {
            "truncated": True,
            "budget_tokens": int(budget_tokens),
            "raw_messages": len(messages),
            "final_messages": len(out),
            "kept_system_messages": len(kept_system),
            "used_summary": bool(used_summary),
            "dropped_history_messages": len(dropped_history),
            "dropped_from_tail": dropped_from_tail,
            "clipped_messages": clipped_messages,
            "final_tokens": int(out_tok),
        }

    @staticmethod
    def _messages_to_text(messages: List[OllamaMessage]) -> str:
        parts = []
        for m in messages:
            s = m.role.upper() + ": " + (m.content or "")
            if m.tool_calls:
                for tc in m.tool_calls:
                    fn = tc.function
                    s += f" [tool_call: {fn.name}({fn.arguments})]"
            parts.append(s)
        return "\n\n".join(parts)


def messages_to_text(messages: List[OllamaMessage]) -> str:
    """Aggregate message text for classification or token counting."""
    return Truncator._messages_to_text(messages)


def make_transport_summarizer(transport, *, model_name: str = "local-qwen3.6-27b-a", summary_tokens: int = 1200, emit_diag=None, session_id: str = "", request_id: str = ""):
    """Create a summarizer callback that uses the LiteLLM transport.

    Returns a callable ``(dropped: List[OllamaMessage], budget: int) -> Optional[str]``
    suitable for passing as the ``summarizer`` argument to ``Truncator``.
    """
    import json as _json

    def _summarize(dropped: List[OllamaMessage], budget: int) -> Optional[str]:
        src = messages_to_text(dropped)
        if len(src) > 40000:
            src = src[:20000] + "\n...[clipped input for summarization]...\n" + src[-20000:]

        prompts = [
            {"role": "system", "content": (
                "Summarize the prior conversation for continuity.\n"
                "Keep concrete requirements, decisions, constraints, errors, configs, and TODOs.\n"
                "Be concise and factual. No extra commentary."
            )},
            {"role": "user", "content": src},
        ]

        try:
            import asyncio
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            max_tokens = max(128, min(2000, int(budget)))

            async def _call():
                return await transport.completion(
                    model=model_name,
                    messages=prompts,
                    extra={"temperature": 0, "max_tokens": max_tokens},
                )

            if loop and loop.is_running():
                import concurrent.futures
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = None
                try:
                    future = pool.submit(asyncio.run, _call())
                    resp = future.result(timeout=30.0)
                except concurrent.futures.TimeoutError as e:
                    if future is not None:
                        future.cancel()
                    _shutdown_executor(pool, wait=False, cancel_futures=True)
                    raise TimeoutError("summary timeout after 30.0 seconds") from e
                except Exception:
                    _shutdown_executor(pool, wait=True)
                    raise
                else:
                    _shutdown_executor(pool, wait=True)
            else:
                resp = asyncio.run(_call())

            from app.transport import extract_choice_text
            out = extract_choice_text(resp)
            return (out or "").strip() or None
        except Exception as e:
            if emit_diag:
                emit_diag("trunc_summary_error", error=str(e))
            return "Summary unavailable (summarization error)."

    return _summarize


__all__ = [
    "TruncationConfig",
    "TruncationResult",
    "Truncator",
    "messages_to_text",
    "make_transport_summarizer",
]
