"""Tests for app.classifiers."""

from app.classifiers import (
    normalize_classifier_output,
    aggregate_text_for_classification,
    preclassify,
    has_gemini_trigger,
    has_smart_trigger,
    ClassifierCache,
)
from app.schemas import OllamaMessage


class TestNormalizeClassifierOutput:
    def test_empty_dict_fills_defaults(self):
        result = normalize_classifier_output({})
        assert result["difficulty"] == "normal"
        assert result["domain"] == "general"
        assert result["subdomain"] == "other"
        assert result["requires_long_context"] is False

    def test_partial_dict_preserves_values(self):
        result = normalize_classifier_output({"domain": "code"})
        assert result["domain"] == "code"
        assert result["difficulty"] == "normal"

    def test_non_dict_returns_defaults(self):
        result = normalize_classifier_output("not a dict")
        assert result["domain"] == "general"

    def test_none_returns_defaults(self):
        result = normalize_classifier_output(None)
        assert result["domain"] == "general"


class TestAggregateTextForClassification:
    def test_includes_system_and_user(self):
        msgs = [
            OllamaMessage(role="system", content="You are helpful."),
            OllamaMessage(role="user", content="Hello"),
            OllamaMessage(role="assistant", content="Hi there"),
        ]
        text = aggregate_text_for_classification(msgs)
        assert "SYSTEM: You are helpful." in text
        assert "USER: Hello" in text
        assert "ASSISTANT: Hi there" not in text  # assistant excluded

    def test_includes_tool_messages(self):
        msgs = [
            OllamaMessage(role="user", content="call the API"),
            OllamaMessage(role="tool", content="result: 42"),
        ]
        text = aggregate_text_for_classification(msgs)
        assert "TOOL: result: 42" in text


class TestPreclassify:
    def test_stacktrace_returns_code(self):
        msgs = [OllamaMessage(role="user", content="Traceback (most recent call last):\n  File \"test.py\", line 1\nTypeError: error")]
        result = preclassify(msgs)
        assert result is not None
        assert result["domain"] == "code"
        assert result["task"] == "debug"
        assert result["needs_strictness"] is True

    def test_diff_returns_code(self):
        msgs = [OllamaMessage(role="user", content="diff --git a/file.py b/file.py\n@@ -1,3 +1,4 @@\n-old line\n+new line")]
        result = preclassify(msgs)
        assert result is not None
        assert result["domain"] == "code"

    def test_cli_command_returns_code(self):
        msgs = [OllamaMessage(role="user", content="$ sudo apt-get install python3\n```python\ndef foo(): pass\n```")]
        result = preclassify(msgs)
        # CLI (score 2) + fence (score 1) = 3, should classify
        assert result is not None
        assert result["domain"] == "code"

    def test_general_question_returns_none(self):
        msgs = [OllamaMessage(role="user", content="What is the weather today?")]
        result = preclassify(msgs)
        # No code signals, should return None
        assert result is None

    def test_legal_markers_suppress_code(self):
        msgs = [OllamaMessage(role="user", content="```python\nx = 1\n```\nThe agreement whereas the parties hereby...")]
        result = preclassify(msgs)
        # fence (1) + code_tokens (1) = 2, legal markers (-3) = -1, should return None
        assert result is None

    def test_empty_messages_returns_none(self):
        result = preclassify([OllamaMessage(role="user", content="")])
        assert result is None

    def test_long_code_sets_long_context(self):
        long_code = "def foo():\n    pass\n" * 1000  # > 24000 chars
        msgs = [OllamaMessage(role="user", content=long_code)]
        result = preclassify(msgs)
        if result is not None:
            assert result["requires_long_context"] is True


class TestHasGeminiTrigger:
    def test_trigger_present(self):
        msgs = [OllamaMessage(role="user", content="use large context non-confidential for this")]
        assert has_gemini_trigger(msgs) is True

    def test_trigger_absent(self):
        msgs = [OllamaMessage(role="user", content="normal request")]
        assert has_gemini_trigger(msgs) is False


class TestHasSmartTrigger:
    def test_trigger_present(self):
        msgs = [OllamaMessage(role="user", content="Please use the smart model for this")]
        assert has_smart_trigger(msgs) is True

    def test_trigger_absent(self):
        msgs = [OllamaMessage(role="user", content="normal request")]
        assert has_smart_trigger(msgs) is False


class TestClassifierCache:
    def test_cache_hit(self):
        cache = ClassifierCache(ttl_seconds=60, max_entries=100)
        msgs = [OllamaMessage(role="user", content="test cache hit")]
        cache.set(msgs, {"domain": "code"})
        result = cache.get(msgs)
        assert result is not None
        assert result["domain"] == "code"

    def test_cache_miss(self):
        cache = ClassifierCache(ttl_seconds=60, max_entries=100)
        msgs = [OllamaMessage(role="user", content="test cache miss")]
        result = cache.get(msgs)
        assert result is None

    def test_cache_disabled(self):
        cache = ClassifierCache(enabled=False)
        msgs = [OllamaMessage(role="user", content="disabled cache")]
        cache.set(msgs, {"domain": "code"})
        result = cache.get(msgs)
        assert result is None

    def test_cache_expiry(self):
        import time
        cache = ClassifierCache(ttl_seconds=1, max_entries=100)
        msgs = [OllamaMessage(role="user", content="expiry test")]
        cache.set(msgs, {"domain": "code"})
        result = cache.get(msgs)
        assert result is not None
        time.sleep(1.5)
        result = cache.get(msgs)
        assert result is None

    def test_cache_max_entries(self):
        cache = ClassifierCache(ttl_seconds=60, max_entries=5)
        for i in range(10):
            msgs = [OllamaMessage(role="user", content=f"entry {i}")]
            cache.set(msgs, {"domain": "general"})
        assert len(cache._cache) <= 5
