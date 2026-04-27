"""Shared test fixtures for the router-ollama test suite."""

import os
import tempfile

import pytest

# Disable metrics DB for all tests
os.environ["ROUTER_METRICS_DB_ENABLED"] = "0"


@pytest.fixture
def config():
    """Return a RouterConfig with sensible test defaults."""
    from app.config import RouterConfig, ModelEntry

    return RouterConfig(
        public_model_name="TestRouter:latest",
        models=[
            ModelEntry(name="local-a", tag="qwen3.6:27b", api_base="http://localhost:11434", expense_rank=10, num_ctx=64000),
            ModelEntry(name="local-b", tag="qwen3.6:27b", api_base="http://localhost:11435", expense_rank=11, num_ctx=64000),
            ModelEntry(name="cloud", tag="kimi-k2.6:cloud", api_base="http://localhost:11435", expense_rank=999, num_ctx=128000),
        ],
        local_backend_models=["local-a", "local-b"],
        cloud_model_name="cloud",
        metrics_db_enabled=False,
        metrics_db_path=":memory:",
    )


@pytest.fixture
def token_counter():
    """Return a TokenCounter with HF disabled for fast tests."""
    from app.tokens import TokenCounter
    return TokenCounter(high_cost_enabled=False)


@pytest.fixture
def classifier_cache():
    """Return a ClassifierCache for tests."""
    from app.classifiers import ClassifierCache
    return ClassifierCache(enabled=True, ttl_seconds=60, max_entries=100)


@pytest.fixture
def health_store():
    """Return a BackendHealthStore for tests."""
    from app.backends import BackendHealthStore
    return BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)


@pytest.fixture
def router_state():
    """Return a fresh RouterState for tests."""
    from app.state import RouterState
    return RouterState(hostname="testhost", pid=12345, start_time=1000000.0)


@pytest.fixture
def app(config):
    """Return a FastAPI test app with all routes wired."""
    from app.main import create_app
    return create_app(config=config)


@pytest.fixture
def client(app):
    """Return an httpx AsyncClient for testing."""
    import asyncio
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=app)

    async def _client():
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            return ac

    # For sync tests, we just return the transport and app for manual use
    return app


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "e2e: end-to-end test against live router")
