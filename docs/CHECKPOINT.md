# Checkpoint

**Last updated**: 2026-04-27 (Codex multi-turn tool loop fixed; compatibility planning added)  
**Codex session**: Phase 2/3 complete, production-hardening pass completed, Codex Responses compatibility hardening in progress

---

## Completed Work

### Phase 1 — Module Extraction & Unit Tests ✅
All 13 modules extracted. The suite has since grown beyond the original
Phase 1 count and now rolls into a deterministic workspace result of
`178 passed, 29 skipped`, plus environment-dependent live e2e coverage.

### Phase 2 — Transport Layer Wiring ✅

| Task | Status | Details |
|------|--------|---------|
| 2A: Wire litellm.Router in lifespan | ✅ Done | `app/transport.py` → `LiteLLMTransport.create()` in `app/main.py` |
| 2B: Non-streaming chat execution | ✅ Done | `_handle_nonstream()` in `app/ollama_api.py` |
| 2C: Streaming NDJSON chat | ✅ Done | `_handle_stream()` + `ndjson_stream()` in `app/ollama_api.py` |
| 2D: `classify_prompt()` | ✅ Done | `RouterService.classify_prompt()` in `app/routing.py` |
| 2E: SSE streaming for `/v1/responses` | ✅ Done | Full SSE + non-streaming in `app/responses_api.py` |
| 2F: Remaining helpers | ✅ Done | `build_perf_stats`, `_sanitize_semverish`, etc. |

### Phase 3 — Wiring into Handlers ✅

| Task | Status | Details |
|------|--------|---------|
| `classify_prompt` wired into `api_chat` | ✅ Done | Called before `choose_model()`, result passed as `llm_classifier` kwarg |
| `make_transport_summarizer` wired into Truncator | ✅ Done | `api_chat()` creates `Truncator` with summarizer when transport available |
| Startup health probes | ✅ Done | `probe_backend_health()` + `probe_cloud_model_access()` in daemon thread |
| Dashboard health + cloud_status | ✅ Done | Fixed `local_models` bug, proper `cloud_status.snapshot()` |

### Startup Scripts ✅

| Script | Status | Details |
|--------|--------|---------|
| `scripts/start.sh` | ✅ Fixed | Uses `PROJECT_DIR`, `.venv/bin/python -m uvicorn` |
| `scripts/stop.sh` | ✅ Fixed | Uses `PROJECT_DIR` |
| `scripts/restart.sh` | ✅ Fixed | Uses `PROJECT_DIR` |
| `scripts/status.sh` | ✅ Fixed | Uses `PROJECT_DIR` and reports process, health, metrics, and logs |
| `scripts/run_e2e.sh` | ✅ New | Auto start/stop, `--keep` flag, env var config |

### Live E2E Coverage ✅

`tests/test_e2e.py` contains 29 live-router tests covering health, chat,
streaming, generate, responses, routing, and backend health behavior.

Current execution is environment-dependent:

- in backend-enabled environments, these tests exercise the running HTTP service
- automated live e2e still depends on a backend-enabled environment and may skip
  when live backends or localhost HTTP access are unavailable

### Classifier Toggle ✅

| Change | Details |
|--------|---------|
| `ROUTER_CLASSIFIER_ENABLED` | New env var, default `"0"` (disabled) |
| `config.py` | Added `classifier_enabled: bool = _env_bool("ROUTER_CLASSIFIER_ENABLED", "0")` |
| `ollama_api.py` | `classify_prompt()` call guarded by `config.classifier_enabled` |

**Rationale**: E2E testing showed classifier adds 20-90s latency per request (avg ~27.6s).
With classifier disabled, deterministic routing via `choose_model()` still works using
keyword matching and context escalation. Classifier can be re-enabled with
`ROUTER_CLASSIFIER_ENABLED=1` when efficiency is improved (see Phase 8 in BUILD_PLAN.md).

### Production-Hardening Follow-up ✅

| Change | Details |
|--------|---------|
| Non-stream fallback fix | `_handle_nonstream()` now retries using the non-stream health bucket |
| Stream cleanup tests | `tests/test_ollama_api.py` covers timeout/error cleanup and early stream close cleanup |
| Concurrency tests | `tests/test_state.py` and `tests/test_backends.py` now cover concurrent state access and health isolation |
| Persistence test | `ResponseStore` DB-backed round-trip regression added |
| Cutover docs | `docs/CUTOVER_RUNBOOK.md` now documents smoke, cutover, and rollback procedure |
| Local backend strategy | lightweight probes, least-active balancing with LRU tie-breaker, cloud fallback after configurable local wait budget |
| Cloud unavailable recovery | cloud failure can requeue back to the least-active healthy local backend with a configurable long wait budget |
| Metrics parity | `request_start` tracking fixed and fallback metrics now capture cloud fallback, cloud unavailability, and local requeues |
| Codex tool-loop fix | streamed function-call arguments now normalize to canonical JSON, and follow-up Responses inputs defensively normalize Python-literal argument strings before native Ollama translation |
| Responses adapter hardening | structured `function_call` and `function_call_output` input now survives multi-turn `/v1/responses` tool loops used by Codex |

### Verification ✅

- deterministic suite in this workspace: `178 passed, 29 skipped`
- isolated-port startup verified with `bash scripts/start.sh`
- startup probes executed for local backends and cloud model
- deployed-instance smoke on the production port succeeded for root, health, version, models, `/api/chat` non-stream, `/api/chat` stream, and `/v1/responses`
- smoke metrics after restart showed `3` requests, `3` completions, `0` errors, `0` cloud fallbacks, and `0` local requeues
- a live Codex-style multi-turn `/v1/responses` tool loop no longer dies on the second turn with the prior native Ollama `400` argument-parse failure
- live-router `tests/test_e2e.py` still depends on a backend-enabled environment and was not the mechanism used for the production-port smoke above

---

## Production Readiness Snapshot

The modular app is beyond the scaffold stage and is suitable for staging,
shadow traffic, and cutover rehearsal.

It should not yet be described as the completed production replacement for the
legacy router. Remaining work is concentrated in:

- rollback rehearsal and final environment-specific cutover annotations
- dashboard hardening and observability polish
- classifier latency refactor if the LLM classifier is to be enabled in production
- operator validation of the new fallback metrics under real traffic
- broader Codex request-surface compatibility beyond the currently validated tool-loop path

---

## Architecture Overview

```
Request → api_chat()
  ├─ Token counting
  ├─ classify_prompt() → LLM classifier (ONLY if classifier_enabled=True)
  ├─ choose_model(llm_classifier=result) → routing decision
  ├─ maybe_escalate_for_context() → context overflow check
  ├─ Truncation (with summarizer callback if transport available)
  ├─ Transport available? → _handle_nonstream() or _handle_stream()
  └─ Transport unavailable? → stub JSON response
```

---

## Environment

- **Python**: 3.12.3, **Venv**: `/usr/local/bin/router-ollama/.venv/`
- **litellm**: Via `.pth` → `/usr/local/bin/liteLLM/venv/lib/python3.12/site-packages`
- **Test runner**: `cd /usr/local/bin/router-ollama && .venv/bin/python -m pytest tests/ -v`
- **Deterministic suite**: 178 passed, 29 skipped
- **Live e2e note**: `tests/test_e2e.py` is environment-dependent and currently skips in this sandbox when live backends are unavailable
- **Uvicorn entrypoint**: `app.main:app`
- **Start/stop**: `bash scripts/start.sh`, `bash scripts/stop.sh`
- **E2E runner**: `bash scripts/run_e2e.sh` or `bash scripts/run_e2e.sh --keep`

### File Map

```
/usr/local/bin/router-ollama/
├── app/
│   ├── transport.py          # LiteLLMTransport, response extraction helpers
│   ├── config.py             # RouterConfig, ModelEntry, env loading (+ classifier_enabled)
│   ├── main.py               # App factory, lifespan with probes, transport wiring
│   ├── ollama_api.py         # Full chat/generate with routing, truncation, transport
│   ├── responses_api.py      # Full Responses API with SSE streaming
│   ├── classifiers.py        # preclassify, ClassifierCache, normalize
│   ├── routing.py            # RouterService, choose_model, classify_prompt
│   ├── schemas.py            # Pydantic request/response models
│   ├── tokens.py             # TokenCounter
│   ├── state.py              # ActiveModelTracker, ResponseStore, CloudModelStatus
│   ├── backends.py           # BackendHealthStore, BackendSelector, probes
│   ├── truncation.py         # Truncator, make_transport_summarizer
│   ├── metrics.py            # EventSink, DashboardQueryService
│   └── dashboard.py          # Dashboard HTML + metrics API
├── scripts/
│   ├── start.sh              # ✅ Uses PROJECT_DIR + python -m uvicorn
│   ├── stop.sh               # ✅ Uses PROJECT_DIR
│   ├── restart.sh            # ✅ Uses PROJECT_DIR
│   ├── status.sh             # ✅ Uses PROJECT_DIR
│   └── run_e2e.sh            # ✅ E2E test runner with auto start/stop
├── tests/
│   ├── conftest.py
│   ├── test_backends.py
│   ├── test_classifiers.py
│   ├── test_config.py
│   ├── test_endpoints.py
│   ├── test_e2e.py            # ✅ 29 environment-dependent live router tests
│   ├── test_metrics.py
│   ├── test_ollama_api.py     # ✅ stream cleanup + fallback regressions
│   ├── test_phase2_features.py
│   ├── test_routing.py
│   ├── test_schemas.py
│   ├── test_state.py
│   ├── test_tokens.py
│   └── test_truncation.py
├── docs/
│   ├── BUILD_PLAN.md          # ✅ Updated with Phase 8 (classifier efficiency)
│   ├── CODEX_COMPAT_PLAN.md   # ✅ Plan for full Codex request-surface support
│   └── CHECKPOINT.md
└── archive/2026-04-25-router-ollama.py
```

---

## Next Steps

1. Execute `docs/CUTOVER_RUNBOOK.md`, including rollback rehearsal and environment-specific command capture.
2. Execute `docs/CODEX_COMPAT_PLAN.md` so full Codex request-surface support is built as a deliberate compatibility layer instead of more ad hoc patches.
3. Exercise the cloud-unavailable requeue path against reachable local/cloud backends and confirm the fallback counters match operator expectations.
4. Finish dashboard hardening items: template extraction, fallback-metric review under real traffic, and error-field length caps.
5. Decide whether classifier-enabled production is required; if yes, complete the Phase 8 latency work before enabling it.
