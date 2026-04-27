"""Tests for app.backends."""

import time
from concurrent.futures import ThreadPoolExecutor

import requests

from app.backends import BackendHealthStore, BackendSelector, _backend_mode_key, probe_backend_health


class TestBackendModeKey:
    def test_stream_key(self):
        assert _backend_mode_key(stream=True) == "stream"

    def test_nonstream_key(self):
        assert _backend_mode_key(stream=False) == "nonstream"


class TestBackendHealthStore:
    def test_initial_snapshot_is_empty(self):
        store = BackendHealthStore()
        snap = store.snapshot("model-a", stream=True)
        assert snap["fail_count"] == 0
        assert snap["unhealthy_until"] == 0.0

    def test_record_success(self):
        store = BackendHealthStore()
        models = ["model-a", "model-b"]
        store.record_success("model-a", stream=True, local_models=models)
        snap = store.snapshot("model-a", stream=True)
        assert snap["fail_count"] == 0
        assert snap["last_success_at"] > 0

    def test_record_failure_makes_unhealthy(self):
        store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        models = ["model-a"]
        store.record_failure("model-a", Exception("test error"), stream=True, local_models=models)
        snap = store.snapshot("model-a", stream=True)
        assert snap["fail_count"] == 1
        assert snap["unhealthy_until"] > time.time()

    def test_record_failure_without_health_penalty_only_updates_error(self):
        store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        models = ["model-a"]
        store.record_failure(
            "model-a",
            Exception("slow request"),
            stream=True,
            local_models=models,
            affects_health=False,
        )
        snap = store.snapshot("model-a", stream=True)
        assert snap["fail_count"] == 0
        assert snap["unhealthy_until"] == 0.0
        assert snap["last_error"] == "slow request"

    def test_is_healthy_after_success(self):
        store = BackendHealthStore()
        models = ["model-a"]
        store.record_success("model-a", stream=True, local_models=models)
        assert store.is_healthy("model-a", stream=True, local_models=models) is True

    def test_is_healthy_after_failure(self):
        store = BackendHealthStore(failure_threshold=1)
        models = ["model-a"]
        store.record_failure("model-a", Exception("err"), stream=True, local_models=models)
        assert store.is_healthy("model-a", stream=True, local_models=models) is False

    def test_non_local_always_healthy(self):
        store = BackendHealthStore()
        models = ["model-a"]
        assert store.is_healthy("cloud-model", stream=True, local_models=models) is True

    def test_dashboard_snapshot(self):
        store = BackendHealthStore()
        models = ["model-a", "model-b"]
        api_bases = {"model-a": "http://a:11434", "model-b": "http://b:11434"}
        rows = store.dashboard_snapshot(models, api_bases)
        assert len(rows) == 4  # 2 models x 2 modes

    def test_concurrent_updates_keep_stream_modes_isolated(self):
        store = BackendHealthStore(failure_threshold=2, cooldown_seconds=30.0)
        models = ["model-a", "model-b"]

        def worker(model_name: str, stream: bool):
            for _ in range(200):
                store.record_failure(model_name, Exception("err"), stream=stream, local_models=models)
                store.record_success(model_name, stream=stream, local_models=models)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(worker, "model-a", True),
                pool.submit(worker, "model-a", False),
                pool.submit(worker, "model-b", True),
                pool.submit(worker, "model-b", False),
            ]
            for future in futures:
                future.result()

        for model_name in models:
            assert store.snapshot(model_name, stream=True)["last_success_at"] > 0
            assert store.snapshot(model_name, stream=False)["last_success_at"] > 0


class TestBackendSelector:
    def test_choose_local_healthy(self):
        store = BackendHealthStore()
        active_models = {"model-a": {"active": 0, "last_used": 0.0}, "model-b": {"active": 0, "last_used": 0.0}}
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        models = ["model-a", "model-b"]
        chosen, debug = selector.choose_local(stream=True, local_models=models, cloud_model="cloud")
        assert chosen is not None
        assert chosen in models

    def test_choose_local_all_unhealthy(self):
        store = BackendHealthStore(failure_threshold=1)
        models = ["model-a", "model-b"]
        store.record_failure("model-a", Exception("err"), stream=True, local_models=models)
        store.record_failure("model-b", Exception("err"), stream=True, local_models=models)
        active_models = {"model-a": {"active": 0, "last_used": 0.0}, "model-b": {"active": 0, "last_used": 0.0}}
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        chosen, debug = selector.choose_local(stream=True, local_models=models, cloud_model="cloud")
        assert chosen is None

    def test_fallback_after_failure(self):
        store = BackendHealthStore(failure_threshold=1)
        models = ["model-a", "model-b"]
        store.record_failure("model-a", Exception("err"), stream=True, local_models=models)
        active_models = {"model-a": {"active": 0, "last_used": 0.0}, "model-b": {"active": 0, "last_used": 0.0}}
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        fallback, reason = selector.fallback_after_failure("model-a", stream=True, local_models=models, cloud_model="cloud")
        assert fallback == "model-b"
        assert reason == "retry_other_local_backend"

    def test_fallback_to_cloud(self):
        store = BackendHealthStore(failure_threshold=1)
        models = ["model-a"]
        store.record_failure("model-a", Exception("err"), stream=True, local_models=models)
        active_models = {"model-a": {"active": 0, "last_used": 0.0}}
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        fallback, reason = selector.fallback_after_failure("model-a", stream=True, local_models=models, cloud_model="cloud")
        assert fallback == "cloud"
        assert reason == "retry_cloud_fallback"

    def test_choose_local_prefers_least_recently_used_tie_break(self):
        store = BackendHealthStore()
        active_models = {
            "model-a": {"active": 0, "last_used": 200.0},
            "model-b": {"active": 0, "last_used": 100.0},
        }
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        chosen, _ = selector.choose_local(stream=True, local_models=["model-a", "model-b"], cloud_model="cloud")
        assert chosen == "model-b"

    def test_choose_local_prefers_least_active_even_over_threshold(self):
        store = BackendHealthStore()
        active_models = {
            "model-a": {"active": 5, "last_used": 200.0},
            "model-b": {"active": 3, "last_used": 100.0},
        }
        selector = BackendSelector(health_store=store, active_models=active_models, active_threshold=2)
        chosen, debug = selector.choose_local(stream=True, local_models=["model-a", "model-b"], cloud_model="cloud")
        assert chosen == "model-b"
        assert debug["reason"] == "least_active_healthy_over_threshold"

    def test_choose_local_can_enforce_active_threshold(self):
        store = BackendHealthStore()
        active_models = {
            "model-a": {"active": 5, "last_used": 200.0},
            "model-b": {"active": 3, "last_used": 100.0},
        }
        selector = BackendSelector(
            health_store=store,
            active_models=active_models,
            active_threshold=2,
            enforce_active_threshold=True,
        )
        chosen, debug = selector.choose_local(stream=True, local_models=["model-a", "model-b"], cloud_model="cloud")
        assert chosen is None
        assert debug["reason"] == "healthy_backends_over_threshold"


class TestBackendProbes:
    def test_probe_backend_health_uses_lightweight_endpoint_and_marks_both_modes(self, monkeypatch):
        store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)
        seen = {}

        class FakeResponse:
            status_code = 200

        def fake_get(url, timeout):
            seen["url"] = url
            seen["timeout"] = timeout
            return FakeResponse()

        monkeypatch.setattr(requests, "get", fake_get)

        ok = probe_backend_health(
            "model-a",
            api_base="http://backend:11434",
            probe_path="/api/version",
            timeout_seconds=7.0,
            health_store=store,
            local_models=["model-a"],
        )

        assert ok is True
        assert seen["url"] == "http://backend:11434/api/version"
        assert store.snapshot("model-a", stream=True)["last_probe_at"] > 0
        assert store.snapshot("model-a", stream=False)["last_probe_at"] > 0

    def test_probe_backend_health_failure_marks_backend_unhealthy(self, monkeypatch):
        store = BackendHealthStore(failure_threshold=1, cooldown_seconds=30.0)

        def fake_get(url, timeout):
            raise requests.Timeout("probe timeout")

        monkeypatch.setattr(requests, "get", fake_get)

        ok = probe_backend_health(
            "model-a",
            api_base="http://backend:11434",
            probe_path="/",
            timeout_seconds=7.0,
            health_store=store,
            local_models=["model-a"],
        )

        assert ok is False
        assert store.is_healthy("model-a", stream=True, local_models=["model-a"]) is False
        assert store.is_healthy("model-a", stream=False, local_models=["model-a"]) is False
