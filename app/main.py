"""Application factory and route registration entrypoint.

This module creates the FastAPI app, wires in all configuration, state,
and route modules, and provides the ASGI application object.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import RouterConfig, load_config
from app.tokens import TokenCounter, default_counter
from app.classifiers import ClassifierCache
from app.state import RouterState, create_router_state
from app.backends import BackendHealthStore, BackendSelector
from app.routing import RouterService
from app.metrics import EventSink
from app.transport import LiteLLMTransport

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL_NAME = os.getenv("ROUTER_LOG_LEVEL", "INFO").upper()
LOG_LEVEL = getattr(logging, LOG_LEVEL_NAME, logging.INFO)


class OneLineFormatter(logging.Formatter):
    """Force all log records onto a single line."""
    def format(self, record: logging.LogRecord) -> str:
        s = super().format(record)
        return s.replace("\n", " | ").replace("\r", " ").replace("\t", " ")


_handler = logging.StreamHandler()
_handler.setLevel(LOG_LEVEL)
_handler.setFormatter(OneLineFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
logging.basicConfig(level=LOG_LEVEL, handlers=[_handler], force=True)

logger = logging.getLogger("ollama-router")

# Also configure the litellm logger if litellm is available
try:
    _lite_logger = logging.getLogger("LiteLLM")
    _lite_logger.setLevel(LOG_LEVEL)
    _lite_logger.handlers.clear()
    _lite_logger.addHandler(_handler)
    _lite_logger.propagate = False
except Exception:
    pass


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app(*, config: RouterConfig | None = None) -> FastAPI:
    """Build and return the fully-wired FastAPI application."""
    cfg = config or load_config()

    # -- Subsystems -----------------------------------------------------------
    token_counter = default_counter()
    classifier_cache = ClassifierCache(
        enabled=cfg.classifier_cache_enabled,
        ttl_seconds=cfg.classifier_cache_ttl,
        max_entries=cfg.classifier_cache_max,
    )
    health_store = BackendHealthStore(
        failure_threshold=cfg.backend_failure_threshold,
        cooldown_seconds=cfg.backend_failure_cooldown,
        probe_timeout=cfg.backend_probe_timeout,
        coldstart_probe_enabled=cfg.backend_coldstart_probe,
    )
    router_state = create_router_state()

    # Response store with DB persistence
    metrics = EventSink(
        db_enabled=cfg.metrics_db_enabled,
        db_path=cfg.metrics_db_path,
        db_timeout=cfg.metrics_db_timeout,
        log_dir=cfg.diag_log_dir,
        log_file=cfg.diag_log_file,
        hostname=router_state.hostname,
        pid=router_state.pid,
    )

    # Wire response store to metrics DB
    router_state.responses._db_sink = metrics

    # Backend selector
    backend_selector = BackendSelector(
        health_store=health_store,
        active_models=router_state.active_models._models,
        active_threshold=cfg.active_threshold,
        enforce_active_threshold=cfg.enforce_active_threshold,
        strategy=cfg.load_balance_strategy,
    )

    # LiteLLM transport (creates litellm.Router if available)
    transport = LiteLLMTransport.create(cfg)

    # Routing service
    routing_svc = RouterService(
        config=cfg,
        token_counter=token_counter,
        classifier_cache=classifier_cache,
        health_store=health_store,
        backend_selector=backend_selector,
        state=router_state,
        emit_diag=metrics.emit,
    )

    # -- Lifespan -------------------------------------------------------------
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        metrics.init_db()
        logger.info(
            "Router started HOST=%s PID=%s LEVEL=%s PUBLIC_MODEL_NAME=%s transport=%s",
            router_state.hostname,
            router_state.pid,
            LOG_LEVEL_NAME,
            cfg.public_model_name,
            "litellm" if transport.available else "stub",
        )

        # -- Startup health probes ---------------------------------------------
        import threading
        from app.backends import probe_backend_health, probe_cloud_model_access
        from app.config import model_api_base_map, model_provider_tag_map

        api_base_map = model_api_base_map(cfg)
        tag_map = model_provider_tag_map(cfg)

        def _run_probes():
            for model_name in cfg.local_backend_models:
                base = api_base_map.get(model_name, "")
                if base:
                    ok = probe_backend_health(
                        model_name,
                        api_base=base,
                        probe_path=cfg.backend_probe_path,
                        timeout_seconds=cfg.backend_probe_timeout,
                        health_store=health_store,
                        local_models=cfg.local_backend_models,
                    )
                    logger.info("probe backend model=%s ok=%s", model_name, ok)

            cloud_base = api_base_map.get(cfg.cloud_model_name, "")
            cloud_tag = tag_map.get(cfg.cloud_model_name, "")
            if cloud_base and cloud_tag:
                status = probe_cloud_model_access(
                    model_tag=cloud_tag,
                    api_base=cloud_base,
                    cloud_status=router_state.cloud_status,
                    timeout_seconds=cfg.backend_probe_timeout,
                    probe_path=cfg.backend_probe_path,
                )
                logger.info("probe cloud model=%s ok=%s", cfg.cloud_model_name, status.get("ok"))

        probe_thread = threading.Thread(target=_run_probes, name="startup-probes", daemon=True)
        probe_thread.start()

        yield

    # -- App ------------------------------------------------------------------
    app = FastAPI(title="router-ollama", version="0.1.0", lifespan=lifespan)

    # Store subsystems on app.state for route handlers to access
    app.state.config = cfg
    app.state.token_counter = token_counter
    app.state.classifier_cache = classifier_cache
    app.state.health_store = health_store
    app.state.backend_selector = backend_selector
    app.state.router_state = router_state
    app.state.metrics = metrics
    app.state.routing_service = routing_svc
    app.state.cloud_status = router_state.cloud_status
    app.state.transport = transport

    # -- Route registration ---------------------------------------------------
    from app.ollama_api import router as ollama_router
    from app.responses_api import router as responses_router
    from app.dashboard import router as dashboard_router

    app.include_router(ollama_router)
    app.include_router(responses_router)
    app.include_router(dashboard_router)

    return app


app = create_app()

__all__ = ["app", "create_app"]
