"""Backend health tracking and probe logic.

Manages the health state of local backend models, including failure
counting, cooldown windows, cold-start probing, and fallback selection.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ollama-router.backends")


@dataclass
class BackendHealthRecord:
    """Per-mode (stream / non-stream) health state for one backend."""
    fail_count: int = 0
    unhealthy_until: float = 0.0
    last_error: str = ""
    last_success_at: float = 0.0
    last_probe_at: float = 0.0


def _backend_mode_key(*, stream: bool) -> str:
    return "stream" if stream else "nonstream"


@dataclass
class BackendHealthStore:
    """Thread-safe store for backend health state."""

    failure_threshold: int = 1
    cooldown_seconds: float = 300.0
    probe_timeout: float = 8.0
    coldstart_probe_enabled: bool = True

    _health: Dict[str, Dict[str, BackendHealthRecord]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self, model_name: str, *, stream: bool) -> Dict[str, Any]:
        """Return a plain dict snapshot of health state for one model+mode."""
        mode = _backend_mode_key(stream=stream)
        with self._lock:
            rec = self._health.get(model_name, {}).get(mode)
            if rec is None:
                return self._empty()
            return {
                "fail_count": rec.fail_count,
                "unhealthy_until": rec.unhealthy_until,
                "last_error": rec.last_error,
                "last_success_at": rec.last_success_at,
                "last_probe_at": rec.last_probe_at,
            }

    def is_healthy(self, model_name: str, *, stream: bool, local_models: List[str]) -> bool:
        """Return True if the model is healthy (or is not a local model)."""
        if model_name not in local_models:
            return True
        rec = self.snapshot(model_name, stream=stream)
        return time.time() >= float(rec.get("unhealthy_until", 0.0))

    def record_success(self, model_name: str, *, stream: bool, local_models: List[str]) -> None:
        if model_name not in local_models:
            return
        mode = _backend_mode_key(stream=stream)
        now = time.time()
        with self._lock:
            model_rec = self._health.setdefault(model_name, {})
            rec = model_rec.setdefault(mode, BackendHealthRecord())
            rec.fail_count = 0
            rec.unhealthy_until = 0.0
            rec.last_error = ""
            rec.last_success_at = now

    def record_failure(
        self,
        model_name: str,
        err: Exception,
        *,
        stream: bool,
        local_models: List[str],
        affects_health: bool = True,
    ) -> None:
        if model_name not in local_models:
            return
        mode = _backend_mode_key(stream=stream)
        now = time.time()
        err_s = str(err)
        with self._lock:
            model_rec = self._health.setdefault(model_name, {})
            rec = model_rec.setdefault(mode, BackendHealthRecord())
            rec.last_error = err_s
            if not affects_health:
                return
            rec.fail_count += 1
            if rec.fail_count >= max(1, self.failure_threshold):
                rec.unhealthy_until = now + max(1.0, self.cooldown_seconds)

    def record_probe(self, model_name: str, *, stream: bool) -> None:
        mode = _backend_mode_key(stream=stream)
        now = time.time()
        with self._lock:
            model_rec = self._health.setdefault(model_name, {})
            rec = model_rec.setdefault(mode, BackendHealthRecord())
            rec.last_probe_at = now

    @staticmethod
    def _empty() -> Dict[str, Any]:
        return {
            "fail_count": 0,
            "unhealthy_until": 0.0,
            "last_error": "",
            "last_success_at": 0.0,
            "last_probe_at": 0.0,
        }

    def dashboard_snapshot(self, local_models: List[str], api_base_map: Dict[str, str]) -> List[Dict[str, Any]]:
        """Return dashboard-friendly health rows for all local models."""
        now = time.time()
        rows: List[Dict[str, Any]] = []
        for model_name in local_models:
            for stream in (False, True):
                snap = self.snapshot(model_name, stream=stream)
                rows.append({
                    "model": model_name,
                    "mode": _backend_mode_key(stream=stream),
                    "api_base": api_base_map.get(model_name, ""),
                    "healthy": self.is_healthy(model_name, stream=stream, local_models=local_models),
                    "fail_count": int(snap.get("fail_count", 0)),
                    "cooldown_remaining_s": max(0.0, float(snap.get("unhealthy_until", 0.0)) - now),
                    "last_success_at": float(snap.get("last_success_at", 0.0)),
                    "last_probe_at": float(snap.get("last_probe_at", 0.0)),
                    "last_error": str(snap.get("last_error", "")),
                })
        return rows


# ---------------------------------------------------------------------------
# Fallback selection
# ---------------------------------------------------------------------------

@dataclass
class BackendSelector:
    """Choose a local backend for a request, accounting for health and load."""

    health_store: BackendHealthStore
    active_models: Dict[str, Dict[str, Any]]  # shared mutable state from app.state
    active_threshold: int = 2
    enforce_active_threshold: bool = False
    strategy: str = "least_active"

    def choose_local(self, *, stream: bool, local_models: List[str], cloud_model: str) -> Tuple[Optional[str], Dict[str, Any]]:
        """Select the least-loaded healthy local backend, or None."""
        debug: Dict[str, Any] = {
            "strategy": self.strategy,
            "active_threshold": int(self.active_threshold),
            "enforce_active_threshold": bool(self.enforce_active_threshold),
        }

        candidates = [m for m in local_models if self.health_store.is_healthy(m, stream=stream, local_models=local_models)]
        if not candidates:
            debug["reason"] = "all_local_backends_unhealthy"
            return None, debug

        # Cold-start probe
        if self.health_store.coldstart_probe_enabled and len(candidates) > 1:
            same_active = self._active_count(candidates[0]) == self._active_count(candidates[1])
            no_history = all(
                float(self.health_store.snapshot(m, stream=stream).get("last_success_at", 0.0)) <= 0.0
                and float(self.health_store.snapshot(m, stream=stream).get("last_probe_at", 0.0)) <= 0.0
                for m in candidates
            )
            if same_active and no_history:
                # Caller should probe these candidates externally
                debug["reason"] = "coldstart_probe_needed"
                debug["candidates"] = candidates
                # For now, fall through to normal selection. Startup probes already
                # exercise the lightweight configured backend health endpoint.

        ranked = self._sort_candidates(candidates, stream=stream)
        if not ranked:
            debug["reason"] = "no_ranked_candidates"
            return None, debug

        debug["candidates"] = [
            {
                "model": m,
                "active": self._active_count(m),
                "last_used": self._last_used(m),
                "last_success_at": self._last_success_at(m, stream=stream),
            }
            for m in ranked
        ]

        chosen = ranked[0]
        chosen_active = self._active_count(chosen)
        debug["selected_active"] = chosen_active

        if self.enforce_active_threshold and chosen_active > self.active_threshold:
            debug["reason"] = "healthy_backends_over_threshold"
            return None, debug

        debug["reason"] = "least_active_healthy_over_threshold" if chosen_active > self.active_threshold else "least_active_healthy"
        return chosen, debug

    def fallback_after_failure(self, model_name: str, *, stream: bool, local_models: List[str], cloud_model: str) -> Tuple[str, str]:
        """Select a fallback model after a failure."""
        if model_name == cloud_model:
            return model_name, "cloud_no_retry"
        candidates = [m for m in local_models if m != model_name and self.health_store.is_healthy(m, stream=stream, local_models=local_models)]
        if candidates:
            candidates = self._sort_candidates(candidates, stream=stream)
            return candidates[0], "retry_other_local_backend"
        return cloud_model, "retry_cloud_fallback"

    def _active_count(self, model_name: str) -> int:
        rec = self.active_models.get(model_name) or {}
        try:
            return int(rec.get("active", 0))
        except Exception:
            return 0

    def _last_used(self, model_name: str) -> float:
        rec = self.active_models.get(model_name) or {}
        try:
            return float(rec.get("last_used", 0.0))
        except Exception:
            return 0.0

    def _last_success_at(self, model_name: str, *, stream: bool) -> float:
        try:
            return float(self.health_store.snapshot(model_name, stream=stream).get("last_success_at", 0.0))
        except Exception:
            return 0.0

    def _sort_candidates(self, candidates: List[str], *, stream: bool) -> List[str]:
        if self.strategy == "least_recently_used":
            return sorted(
                candidates,
                key=lambda m: (
                    self._active_count(m),
                    self._last_used(m),
                    -self._last_success_at(m, stream=stream),
                    m,
                ),
            )
        return sorted(
            candidates,
            key=lambda m: (
                self._active_count(m),
                self._last_used(m),
                -self._last_success_at(m, stream=stream),
                m,
            ),
        )


# ---------------------------------------------------------------------------
# Backend health probes
# ---------------------------------------------------------------------------

def _mark_probe_result(
    model_name: str,
    *,
    ok: bool,
    err: Optional[Exception],
    health_store: Optional[BackendHealthStore],
    local_models: List[str],
) -> None:
    if health_store is None or model_name not in local_models:
        return
    for stream in (False, True):
        if ok:
            health_store.record_success(model_name, stream=stream, local_models=local_models)
        else:
            health_store.record_failure(
                model_name,
                err or Exception("backend probe failed"),
                stream=stream,
                local_models=local_models,
                affects_health=True,
            )
        health_store.record_probe(model_name, stream=stream)


def probe_backend_health(
    model_name: str,
    *,
    api_base: str,
    probe_path: str = "/api/version",
    timeout_seconds: float = 8.0,
    health_store: Optional[BackendHealthStore] = None,
    local_models: Optional[List[str]] = None,
) -> bool:
    """Probe a local backend with a lightweight HTTP endpoint.

    Returns True if the backend responds with a successful HTTP status.
    Updates health_store on success/failure if provided.
    """
    local_models = local_models or []
    if model_name not in local_models:
        return True

    base = api_base.rstrip("/")
    if not base:
        return False

    path = probe_path if probe_path.startswith("/") else f"/{probe_path}"
    try:
        import requests as _requests
        resp = _requests.get(
            f"{base}{path}",
            timeout=(min(3.0, timeout_seconds), timeout_seconds),
        )
        ok = 200 <= int(resp.status_code) < 400
        _mark_probe_result(
            model_name,
            ok=ok,
            err=None if ok else Exception(f"probe returned status {resp.status_code}"),
            health_store=health_store,
            local_models=local_models,
        )
        return ok
    except Exception as e:
        _mark_probe_result(
            model_name,
            ok=False,
            err=e,
            health_store=health_store,
            local_models=local_models,
        )
        return False


def probe_cloud_model_access(
    *,
    model_tag: str,
    api_base: str,
    cloud_status: Optional[Any] = None,
    timeout_seconds: float = 8.0,
    probe_path: str = "/api/version",
) -> Dict[str, Any]:
    """Probe cloud model reachability with a lightweight HTTP endpoint.

    Returns a status dict and updates cloud_status if provided.
    """
    import time as _time

    base = api_base.rstrip("/")
    checked_at = _time.time()
    status: Dict[str, Any] = {
        "checked_at": checked_at,
        "ok": False,
        "status_code": None,
        "error": "",
        "model_tag": model_tag,
        "api_base": base,
    }

    path = probe_path if probe_path.startswith("/") else f"/{probe_path}"
    try:
        import requests as _requests
        resp = _requests.get(
            f"{base}{path}",
            timeout=(3.0, timeout_seconds),
        )
        status["status_code"] = int(resp.status_code)
        if resp.status_code >= 400:
            status["error"] = resp.text[:1000]
        else:
            status["ok"] = True
    except Exception as e:
        status["error"] = str(e)

    if cloud_status is not None:
        cloud_status.update(**status)

    return dict(status)


__all__ = [
    "BackendHealthRecord",
    "BackendHealthStore",
    "BackendSelector",
    "_backend_mode_key",
    "probe_backend_health",
    "probe_cloud_model_access",
]
