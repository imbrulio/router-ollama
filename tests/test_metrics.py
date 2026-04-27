"""Tests for app.metrics."""

import os
import tempfile
from app.metrics import EventSink, DashboardQueryService, _bool_to_int, _safe_json_dumps, _percentile


class TestBoolToInt:
    def test_true(self):
        assert _bool_to_int(True) == 1

    def test_false(self):
        assert _bool_to_int(False) == 0

    def test_non_bool(self):
        assert _bool_to_int(42) is None

    def test_none(self):
        assert _bool_to_int(None) is None


class TestSafeJsonDumps:
    def test_normal_dict(self):
        result = _safe_json_dumps({"a": 1, "b": "hello"})
        assert '"a"' in result

    def test_unserializable(self):
        result = _safe_json_dumps(object())
        assert result == "{}"


class TestPercentile:
    def test_empty_list(self):
        assert _percentile([], 50) is None

    def test_single_value(self):
        assert _percentile([5.0], 50) == 5.0

    def test_median(self):
        result = _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50)
        assert result == 3.0

    def test_p95(self):
        result = _percentile(list(range(1, 101)), 95)
        assert result >= 95


class TestEventSink:
    def test_emit_with_db_disabled(self):
        sink = EventSink(db_enabled=False, db_path="", hostname="test", pid=1)
        # Should not raise
        sink.emit("test_event", key="value")

    def test_init_db_creates_schema(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            db_path = f.name
        try:
            sink = EventSink(db_enabled=True, db_path=db_path, hostname="test", pid=1)
            sink.init_db()
            # Verify the DB was created
            import sqlite3
            with sqlite3.connect(db_path) as conn:
                tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                table_names = {t[0] for t in tables}
                assert "router_events" in table_names
                assert "router_responses" in table_names
        finally:
            os.unlink(db_path)

    def test_emit_and_query(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            db_path = f.name
        try:
            sink = EventSink(db_enabled=True, db_path=db_path, hostname="test", pid=1)
            sink.init_db()
            sink.emit("request_start", session_id="s1", request_id="r1", endpoint="/api/chat", model="local-a")
            sink.emit(
                "cloud_fallback",
                session_id="s1",
                request_id="r1",
                endpoint="/api/chat",
                failed_model="local-a",
                retry_model="cloud",
                reason="local_wait_budget_exceeded",
                wait_budget_seconds=30.0,
                error="timeout",
            )
            sink.emit(
                "cloud_unavailable",
                session_id="s1",
                request_id="r1",
                endpoint="/api/chat",
                model="cloud",
                error="session usage limit reached",
            )
            sink.emit(
                "local_requeue",
                session_id="s1",
                request_id="r1",
                endpoint="/api/chat",
                failed_model="cloud",
                retry_model="local-b",
                reason="cloud_unavailable_requeue",
                wait_budget_seconds=300.0,
            )
            sink.emit("perf", session_id="s1", request_id="r1", model="local-b", duration=1.5, prompt_tokens=100, completion_tokens=50)

            svc = DashboardQueryService(db_path=db_path)
            metrics = svc.get_metrics(window_minutes=60)
            assert metrics["totals"]["requests"] == 1
            assert metrics["fallbacks"]["cloud_fallbacks"] == 1
            assert metrics["fallbacks"]["cloud_unavailable"] == 1
            assert metrics["fallbacks"]["local_requeues"] == 1
            assert metrics["fallbacks"]["recent_events"][0]["event"] in {"cloud_fallback", "cloud_unavailable", "local_requeue"}
        finally:
            os.unlink(db_path)

    def test_persist_and_fetch_response(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            db_path = f.name
        try:
            sink = EventSink(db_enabled=True, db_path=db_path, hostname="test", pid=1)
            sink.init_db()
            sink.persist_response("resp-1", {"id": "resp-1", "status": "completed", "model": "local-a"})
            result = sink.fetch_response("resp-1")
            assert result is not None
            assert result["id"] == "resp-1"
        finally:
            os.unlink(db_path)
