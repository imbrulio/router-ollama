"""Tests for app.tokens."""

from app.tokens import TokenCounter, family_for_internal_model


class TestTokenCounter:
    def test_cheap_estimate_short_text(self):
        tc = TokenCounter(high_cost_enabled=False)
        est = tc.cheap_estimate("Hello world", family="qwen")
        assert est >= 1

    def test_cheap_estimate_empty_string(self):
        tc = TokenCounter(high_cost_enabled=False)
        est = tc.cheap_estimate("", family="qwen")
        assert est == 1

    def test_cheap_estimate_different_families(self):
        tc = TokenCounter(high_cost_enabled=False)
        est_qwen = tc.cheap_estimate("Hello world, this is a test.", family="qwen")
        est_gptoss = tc.cheap_estimate("Hello world, this is a test.", family="gptoss")
        # Different chars-per-token ratios should give different estimates
        # Short text can round to same token count for both families
        # Use longer text to see the difference
        long_text = "A" * 1000 + " B" * 1000 + " C" * 1000
        est_qwen_long = tc.cheap_estimate(long_text, family="qwen")
        est_gptoss_long = tc.cheap_estimate(long_text, family="gptoss")
        assert est_qwen_long != est_gptoss_long

    def test_count_returns_tuple(self):
        tc = TokenCounter(high_cost_enabled=False)
        tokens, debug = tc.count("Hello world", family="qwen")
        assert isinstance(tokens, int)
        assert isinstance(debug, dict)
        assert tokens >= 1
        assert "family" in debug
        assert "final_tokens" in debug

    def test_count_caches_results(self):
        tc = TokenCounter(high_cost_enabled=False)
        text = "This is a test string for caching."
        t1, d1 = tc.count(text, family="qwen")
        t2, d2 = tc.count(text, family="qwen")
        assert t1 == t2
        assert d2.get("cache_hit") is True

    def test_count_different_families_different_keys(self):
        tc = TokenCounter(high_cost_enabled=False)
        text = "Same text different family"
        t1, _ = tc.count(text, family="qwen")
        t2, _ = tc.count(text, family="gptoss")
        # Different families should produce different cache keys
        # (and different estimates)
        assert t1 != t2

    def test_clear_cache(self):
        tc = TokenCounter(high_cost_enabled=False)
        tc.count("Hello", family="qwen")
        assert len(tc._cache) > 0
        tc.clear_cache()
        assert len(tc._cache) == 0

    def test_count_with_ctx_hint(self):
        tc = TokenCounter(high_cost_enabled=False)
        tokens, debug = tc.count("short", family="qwen", ctx_hint=1000)
        # Short text should not trigger high-cost path
        assert debug["trigger_reason"] in ("below_threshold", "high_cost_disabled")


class TestFamilyForInternalModel:
    def test_qwen_family(self):
        assert family_for_internal_model("local-qwen3.6-27b-a") == "qwen"

    def test_gptoss_family(self):
        assert family_for_internal_model("local-gpt-oss-a") == "gptoss"

    def test_default_family(self):
        assert family_for_internal_model("unknown-model") == "qwen"
