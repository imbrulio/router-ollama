"""Tests for app.truncation."""

from app.truncation import Truncator, TruncationConfig
from app.schemas import OllamaMessage


class TestTruncationConfig:
    def test_defaults(self):
        cfg = TruncationConfig()
        assert cfg.enabled is True
        assert cfg.clip_head_chars == 12000

    def test_custom(self):
        cfg = TruncationConfig(enabled=False, tail_tokens=10000)
        assert cfg.enabled is False
        assert cfg.tail_tokens == 10000


class TestClipContent:
    def test_short_text_unchanged(self):
        result = Truncator.clip_content("short text")
        assert result == "short text"

    def test_long_text_clipped(self):
        long_text = "a" * 50000
        result = Truncator.clip_content(long_text, head_chars=100, tail_chars=100, marker="...SNIP...")
        assert len(result) < len(long_text)
        assert "SNIP" in result

    def test_empty_string(self):
        assert Truncator.clip_content("") == ""


class TestTruncator:
    def test_short_messages_not_truncated(self):
        tc = Truncator()
        msgs = [
            OllamaMessage(role="system", content="You are helpful."),
            OllamaMessage(role="user", content="Hello"),
        ]
        result, debug = tc.truncate(msgs, budget_tokens=10000, tail_tokens=5000)
        assert len(result) == 2
        assert debug["truncated"] is False

    def test_disabled_truncation(self):
        tc = Truncator(config=TruncationConfig(enabled=False))
        msgs = [OllamaMessage(role="user", content="hello")]
        result, debug = tc.truncate(msgs, budget_tokens=1, tail_tokens=1)
        assert len(result) == 1
        assert debug.get("reason") == "disabled"

    def test_truncation_preserves_system_message(self):
        tc = Truncator()
        msgs = [
            OllamaMessage(role="system", content="Important system prompt"),
            OllamaMessage(role="user", content="hello"),
        ]
        result, debug = tc.truncate(msgs, budget_tokens=10000, tail_tokens=5000)
        assert any(m.role == "system" for m in result)

    def test_truncation_with_many_messages(self):
        tc = Truncator()
        msgs = [OllamaMessage(role="user", content=f"Message number {i}") for i in range(50)]
        result, debug = tc.truncate(msgs, budget_tokens=200, tail_tokens=100)
        # Should have fewer messages than original
        assert len(result) < 50

    def test_messages_to_text(self):
        msgs = [
            OllamaMessage(role="user", content="Hello"),
            OllamaMessage(role="assistant", content="Hi there"),
        ]
        text = Truncator._messages_to_text(msgs)
        assert "USER: Hello" in text
        assert "ASSISTANT: Hi there" in text
