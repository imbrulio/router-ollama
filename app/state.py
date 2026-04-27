"""In-process state containers and state abstraction boundaries.

Runtime state (active models, response store) lives behind typed store
interfaces so that endpoint and routing code never manipulates raw shared
dicts directly.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ollama-router.state")


# ---------------------------------------------------------------------------
# Active model tracker
# ---------------------------------------------------------------------------

@dataclass
class ActiveModelTracker:
    """Track currently-active model sessions with reference counting."""

    _models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def inc(self, model_name: str) -> None:
        """Increment active count for a model."""
        with self._lock:
            rec = self._models.setdefault(model_name, {"active": 0, "last_used": 0.0})
            rec["active"] = rec.get("active", 0) + 1
            if rec:
                rec["last_used"] = time.time()

    def dec(self, model_name: str) -> None:
        """Decrement active count for a model."""
        with self._lock:
            rec = self._models.get(model_name)
            if rec and rec.get("active", 0) > 0:
                rec["active"] = rec["active"] - 1
            if rec:
                rec["last_used"] = time.time()

    def get(self, model_name: str) -> Dict[str, Any]:
        """Return a snapshot of the model's active state."""
        with self._lock:
            return dict(self._models.get(model_name, {"active": 0, "last_used": 0.0}))

    def active_count(self, model_name: str) -> int:
        rec = self.get(model_name)
        try:
            return int(rec.get("active", 0))
        except Exception:
            return 0

    def all_models(self) -> Dict[str, Dict[str, Any]]:
        """Return a snapshot of all active model states."""
        with self._lock:
            return {k: dict(v) for k, v in self._models.items()}


# ---------------------------------------------------------------------------
# Response store (in-memory LRU + optional DB persistence)
# ---------------------------------------------------------------------------

@dataclass
class ResponseStore:
    """LRU cache for completed responses with optional DB persistence."""

    max_entries: int = 200
    _store: OrderedDict[str, Dict[str, Any]] = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _db_sink: Optional[Any] = None  # Will be wired to metrics.EventSink later

    def put(self, response_id: str, obj: Dict[str, Any]) -> None:
        """Store a response by ID."""
        if not isinstance(response_id, str) or not response_id:
            return
        with self._lock:
            self._store[response_id] = obj
            self._store.move_to_end(response_id)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        if self._db_sink is not None:
            try:
                self._db_sink.persist_response(response_id, obj)
            except Exception as e:
                logger.debug("response_db_persist_failed id=%s err=%s", response_id, e)

    def get(self, response_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a response by ID, falling back to DB if available."""
        with self._lock:
            obj = self._store.get(response_id)
            if obj is not None:
                self._store.move_to_end(response_id)
                return obj
        if self._db_sink is not None:
            try:
                obj = self._db_sink.fetch_response(response_id)
                if isinstance(obj, dict):
                    with self._lock:
                        self._store[response_id] = obj
                        self._store.move_to_end(response_id)
                        while len(self._store) > self.max_entries:
                            self._store.popitem(last=False)
                    return obj
            except Exception as e:
                logger.debug("response_db_fetch_failed id=%s err=%s", response_id, e)
        return None


# ---------------------------------------------------------------------------
# Cloud model status
# ---------------------------------------------------------------------------

@dataclass
class CloudModelStatus:
    """Thread-safe snapshot of cloud model probe status."""

    _status: Dict[str, Any] = field(default_factory=lambda: {
        "checked_at": 0.0,
        "ok": False,
        "status_code": None,
        "error": "",
        "model_tag": "",
        "api_base": "",
    })
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._status.update(kwargs)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)


# ---------------------------------------------------------------------------
# Aggregated runtime state
# ---------------------------------------------------------------------------

@dataclass
class RouterState:
    """Top-level container for all in-process mutable state."""

    active_models: ActiveModelTracker = field(default_factory=ActiveModelTracker)
    responses: ResponseStore = field(default_factory=ResponseStore)
    cloud_status: CloudModelStatus = field(default_factory=CloudModelStatus)

    # Process metadata
    hostname: str = ""
    pid: int = 0
    start_time: float = 0.0


def create_router_state() -> RouterState:
    """Create a fresh RouterState with process metadata filled in."""
    import os
    import socket
    return RouterState(
        hostname=socket.gethostname(),
        pid=os.getpid(),
        start_time=time.time(),
    )


__all__ = [
    "ActiveModelTracker",
    "ResponseStore",
    "CloudModelStatus",
    "RouterState",
    "create_router_state",
]
