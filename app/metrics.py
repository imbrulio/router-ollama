"""Event sink and metrics persistence via SQLite.

All SQL is isolated inside this module.  The EventSink writes diagnostic
events; the MetricsRepository and DashboardQueryService read them back.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ollama-router.metrics")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bool_to_int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return 1 if v else 0
    return None


def _safe_json_dumps(v: Any) -> str:
    try:
        return json.dumps(v, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return "{}"


# ---------------------------------------------------------------------------
# EventSink — writes events to the DB and optional JSON-lines log
# ---------------------------------------------------------------------------

@dataclass
class EventSink:
    """Thread-safe event writer for diagnostics and metrics."""

    db_enabled: bool = True
    db_path: str = ""
    db_timeout: float = 1.5
    log_dir: str = "/var/log/imbrulo"
    log_file: str = "router.json"
    hostname: str = ""
    pid: int = 0

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def init_db(self) -> None:
        """Create the SQLite schema if it doesn't exist."""
        if not self.db_enabled:
            return
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            with sqlite3.connect(self.db_path, timeout=self.db_timeout) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("""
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
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_ts ON router_events(ts_unix)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_event_ts ON router_events(event, ts_unix)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_router_events_model_ts ON router_events(model, ts_unix)")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS router_responses (
                        response_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        status TEXT,
                        model TEXT,
                        payload_json TEXT NOT NULL
                    )
                """)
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
            logger.warning("metrics_db_init_failed path=%s err=%s", self.db_path, e)

    def emit(self, event: str, **data: Any) -> None:
        """Emit a diagnostic event to JSON log and metrics DB."""
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": self.hostname,
            "pid": self.pid,
            "event": event,
            **data,
        }
        diag_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        logger.info("DIAG %s", diag_json)

        # JSON-lines file
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, self.log_file), "a", encoding="utf-8") as f:
                f.write(diag_json + "\n")
        except Exception:
            pass

        self._db_insert(payload)

    def _db_insert(self, payload: Dict[str, Any]) -> None:
        if not self.db_enabled:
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
            with self._lock:
                with sqlite3.connect(self.db_path, timeout=self.db_timeout) as conn:
                    conn.execute("""
                        INSERT INTO router_events (
                            ts_unix,event,session_id,request_id,endpoint,model,chosen,stream,duration,
                            total_service_time,model_compute_time,tokens_per_second,prompt_tokens,
                            completion_tokens,thinking_tokens,total_tokens_used,escalated,truncated,time_to_first_token,status,error,
                            classifier_domain,classifier_subdomain,classifier_task,payload_json
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """, row)
                    conn.commit()
        except Exception as e:
            logger.debug("metrics_db_insert_failed event=%s err=%s", event, e)

    def persist_response(self, response_id: str, obj: Dict[str, Any]) -> None:
        """Write a response record to the DB."""
        if not self.db_enabled:
            return
        try:
            with self._lock:
                with sqlite3.connect(self.db_path, timeout=self.db_timeout) as conn:
                    conn.execute("""
                        INSERT OR REPLACE INTO router_responses (
                            response_id, created_at, status, model, payload_json
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (
                        response_id,
                        str(obj.get("created_at") or _now_created_at()),
                        str(obj.get("status") or ""),
                        str(obj.get("model") or ""),
                        _safe_json_dumps(obj),
                    ))
                    conn.commit()
        except Exception as e:
            logger.debug("response_db_insert_failed response_id=%s err=%s", response_id, e)

    def fetch_response(self, response_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a response record from the DB."""
        if not self.db_enabled:
            return None
        try:
            with self._lock:
                with sqlite3.connect(self.db_path, timeout=self.db_timeout) as conn:
                    conn.row_factory = sqlite3.Row
                    row = conn.execute(
                        "SELECT payload_json FROM router_responses WHERE response_id = ?",
                        (response_id,),
                    ).fetchone()
            if not row:
                return None
            obj = json.loads(row[0])
            return obj if isinstance(obj, dict) else None
        except Exception as e:
            logger.debug("response_db_fetch_failed response_id=%s err=%s", response_id, e)
            return None


# ---------------------------------------------------------------------------
# DashboardQueryService — reads metrics for the dashboard
# ---------------------------------------------------------------------------

def _db_fetchone(db_path: str, sql: str, params: Tuple[Any, ...] = (), *, timeout: float = 1.5) -> Dict[str, Any]:
    with sqlite3.connect(db_path, timeout=timeout) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else {}


def _db_fetchall(db_path: str, sql: str, params: Tuple[Any, ...] = (), *, timeout: float = 1.5) -> List[Dict[str, Any]]:
    with sqlite3.connect(db_path, timeout=timeout) as conn:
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


def _now_created_at() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class DashboardQueryService:
    """Read-only queries for dashboard metrics."""

    db_path: str = ""
    db_timeout: float = 1.5

    def get_metrics(self, window_minutes: int = 60) -> Dict[str, Any]:
        """Return the full dashboard metrics payload for a time window."""
        if not self.db_path:
            return {"error": "metrics_db_not_configured"}

        cutoff_ts = float(time.time() - (window_minutes * 60))
        bucket_seconds = 300 if window_minutes <= 240 else 1800

        totals = _db_fetchone(self.db_path, """
            SELECT
                COALESCE(COUNT(DISTINCT CASE WHEN event='request_start' THEN request_id END), 0) AS request_count,
                COALESCE(SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END), 0) AS perf_count,
                COALESCE(SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error','classifier_error') THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(CASE WHEN event='truncation' THEN 1 ELSE 0 END), 0) AS truncation_count,
                COALESCE(SUM(CASE WHEN event='context_escalation' THEN 1 ELSE 0 END), 0) AS escalation_count
            FROM router_events WHERE ts_unix >= ?
        """, (cutoff_ts,), timeout=self.db_timeout)

        fallbacks = _db_fetchone(self.db_path, """
            SELECT
                COALESCE(SUM(CASE WHEN event='cloud_fallback' THEN 1 ELSE 0 END), 0) AS cloud_fallbacks,
                COALESCE(SUM(CASE WHEN event='cloud_unavailable' THEN 1 ELSE 0 END), 0) AS cloud_unavailable,
                COALESCE(SUM(CASE WHEN event='local_requeue' THEN 1 ELSE 0 END), 0) AS local_requeues
            FROM router_events WHERE ts_unix >= ?
        """, (cutoff_ts,), timeout=self.db_timeout)

        latencies = [
            float(r.get("avg_latency_s", 0.0) or 0.0)
            for r in _db_fetchall(self.db_path, """
                SELECT AVG(COALESCE(duration, 0)) AS avg_latency_s
                FROM router_events
                WHERE ts_unix >= ? AND event IN ('perf','request_end') AND duration IS NOT NULL AND duration > 0
            """, (cutoff_ts,), timeout=self.db_timeout)
        ]

        ttft = [
            float(r.get("ttft", 0.0) or 0.0)
            for r in _db_fetchall(self.db_path, """
                SELECT time_to_first_token AS ttft
                FROM router_events
                WHERE ts_unix >= ? AND event='perf' AND time_to_first_token IS NOT NULL AND time_to_first_token > 0
            """, (cutoff_ts,), timeout=self.db_timeout)
        ]

        tps = [
            float(r.get("tps", 0.0) or 0.0)
            for r in _db_fetchall(self.db_path, """
                SELECT tokens_per_second AS tps
                FROM router_events
                WHERE ts_unix >= ? AND event='perf' AND tokens_per_second IS NOT NULL AND tokens_per_second > 0
            """, (cutoff_ts,), timeout=self.db_timeout)
        ]

        classifier_sources = _db_fetchone(self.db_path, """
            SELECT
                COALESCE(SUM(CASE WHEN event='preclassify_hit' THEN 1 ELSE 0 END), 0) AS preclassify,
                COALESCE(SUM(CASE WHEN event='classifier' THEN 1 ELSE 0 END), 0) AS llm_classifier,
                COALESCE(SUM(CASE WHEN event='classifier_cache_hit' THEN 1 ELSE 0 END), 0) AS classifier_cache_hit
            FROM router_events WHERE ts_unix >= ?
        """, (cutoff_ts,), timeout=self.db_timeout)

        model_mix = _db_fetchall(self.db_path, """
            SELECT model, COUNT(*) AS count FROM router_events
            WHERE ts_unix >= ? AND event='request_start'
            GROUP BY model ORDER BY count DESC
        """, (cutoff_ts,), timeout=self.db_timeout)

        model_outcomes = _db_fetchall(self.db_path, """
            SELECT model,
                SUM(CASE WHEN status='success' THEN 1 ELSE 0 END) AS successes,
                SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors
            FROM router_events
            WHERE ts_unix >= ? AND event IN ('perf','error_nonstream','stream_error')
            GROUP BY model ORDER BY model
        """, (cutoff_ts,), timeout=self.db_timeout)

        route_mix = _db_fetchall(self.db_path, """
            SELECT
                json_extract(payload_json, '$.classifier.domain') AS domain,
                json_extract(payload_json, '$.classifier.reason') AS reason,
                COUNT(*) AS count
            FROM router_events
            WHERE ts_unix >= ? AND event='routing'
            GROUP BY domain, reason ORDER BY count DESC
        """, (cutoff_ts,), timeout=self.db_timeout)

        trend = _db_fetchall(self.db_path, f"""
            SELECT
                CAST((ts_unix / {int(bucket_seconds)}) * {int(bucket_seconds)} AS REAL) AS ts_bucket,
                SUM(CASE WHEN event='request_start' THEN 1 ELSE 0 END) AS requests,
                SUM(CASE WHEN event='perf' THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN event IN ('error_nonstream','stream_error','fatal_error') THEN 1 ELSE 0 END) AS errors,
                AVG(COALESCE(duration, 0)) AS avg_latency_s
            FROM router_events WHERE ts_unix >= ?
            GROUP BY ts_bucket ORDER BY ts_bucket
        """, (cutoff_ts,), timeout=self.db_timeout)

        recent_errors = _db_fetchall(self.db_path, """
            SELECT ts_unix, event, model, endpoint, error
            FROM router_events
            WHERE ts_unix >= ? AND event IN ('error_nonstream','stream_error','fatal_error','classifier_error')
            ORDER BY ts_unix DESC LIMIT 25
        """, (cutoff_ts,), timeout=self.db_timeout)
        for e in recent_errors:
            e["timestamp"] = datetime.fromtimestamp(float(e["ts_unix"]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
            e.pop("ts_unix", None)

        recent_failovers = _db_fetchall(self.db_path, """
            SELECT
                ts_unix,
                event,
                endpoint,
                model,
                json_extract(payload_json, '$.failed_model') AS failed_model,
                json_extract(payload_json, '$.retry_model') AS retry_model,
                json_extract(payload_json, '$.reason') AS reason,
                json_extract(payload_json, '$.wait_budget_seconds') AS wait_budget_seconds,
                error
            FROM router_events
            WHERE ts_unix >= ? AND event IN ('cloud_fallback','cloud_unavailable','local_requeue')
            ORDER BY ts_unix DESC LIMIT 25
        """, (cutoff_ts,), timeout=self.db_timeout)
        for e in recent_failovers:
            e["timestamp"] = datetime.fromtimestamp(float(e["ts_unix"]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
            e.pop("ts_unix", None)

        completed = int(totals.get("perf_count", 0) or 0)
        errors = int(totals.get("error_count", 0) or 0)
        requests = int(totals.get("request_count", 0) or 0)

        return {
            "window_minutes": int(window_minutes),
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "bucket_seconds": int(bucket_seconds),
            "totals": {
                "requests": requests,
                "completed": completed,
                "errors": errors,
                "truncations": int(totals.get("truncation_count", 0) or 0),
                "escalations": int(totals.get("escalation_count", 0) or 0),
            },
            "rates": {
                "success_rate": (completed / (completed + errors)) if (completed + errors) > 0 else None,
                "error_rate": (errors / requests) if requests > 0 else None,
                "truncation_rate": (int(totals.get("truncation_count", 0) or 0) / requests) if requests > 0 else None,
                "escalation_rate": (int(totals.get("escalation_count", 0) or 0) / requests) if requests > 0 else None,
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
            "fallbacks": {
                "cloud_fallbacks": int(fallbacks.get("cloud_fallbacks", 0) or 0),
                "cloud_unavailable": int(fallbacks.get("cloud_unavailable", 0) or 0),
                "local_requeues": int(fallbacks.get("local_requeues", 0) or 0),
                "recent_events": recent_failovers,
            },
            "classifier_sources": {
                "preclassify": int(classifier_sources.get("preclassify", 0) or 0),
                "llm_classifier": int(classifier_sources.get("llm_classifier", 0) or 0),
                "classifier_cache_hit": int(classifier_sources.get("classifier_cache_hit", 0) or 0),
                "cache_hit_rate": (
                    float(classifier_sources.get("classifier_cache_hit", 0) or 0)
                    / float(
                        (classifier_sources.get("classifier_cache_hit", 0) or 0)
                        + (classifier_sources.get("llm_classifier", 0) or 0)
                    )
                ) if (
                    (classifier_sources.get("classifier_cache_hit", 0) or 0)
                    + (classifier_sources.get("llm_classifier", 0) or 0)
                ) > 0 else None,
            },
            "model_mix": model_mix,
            "model_outcomes": model_outcomes,
            "route_mix": route_mix,
            "trend": [
                {
                    "ts": datetime.fromtimestamp(float(r["ts_bucket"]), tz=timezone.utc).isoformat().replace("+00:00", "Z"),
                    "requests": int(r.get("requests", 0) or 0),
                    "completed": int(r.get("completed", 0) or 0),
                    "errors": int(r.get("errors", 0) or 0),
                    "avg_latency_s": float(r["avg_latency_s"]) if isinstance(r.get("avg_latency_s"), (int, float)) else None,
                }
                for r in trend
            ],
            "recent_errors": recent_errors,
        }


__all__ = [
    "EventSink",
    "DashboardQueryService",
    "_bool_to_int",
    "_safe_json_dumps",
    "_now_created_at",
    "_percentile",
]
