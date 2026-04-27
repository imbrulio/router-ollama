# Build Plan: router-ollama Modular Refactor

## Overview

Refactor the monolithic 3,339-line `archive/2026-04-25-router-ollama.py` into a
modular, testable FastAPI application at `/usr/local/bin/router-ollama/`.
Production files in `/usr/local/bin/liteLLM/` remain untouched.

---

## Current Status (2026-04-27)

**Phases 1-3 are effectively complete in the modular app.**

The repo now contains a working FastAPI router with:

- modularized app structure under `app/`
- LiteLLM transport wiring
- non-streaming Ollama-compatible chat/generate execution
- NDJSON streaming for Ollama-style endpoints
- SSE streaming for `/v1/responses`
- truncation with an LLM-backed summarizer hook
- startup health probes and dashboard/metrics plumbing
- lightweight backend probes on configurable HTTP endpoints
- local load balancing by active count with a least-recently-used tie-breaker
- configurable local wait budget before cloud fallback
- configurable local requeue back to the least-active healthy backend when cloud fallback is unavailable
- dashboard metrics for request starts, cloud fallbacks, cloud-unavailable events, and local requeues
- targeted hardening tests for streaming cleanup, timeout-to-cloud fallback, cloud-unavailable local requeue, concurrent state access, backend health isolation, and response persistence
- hardened `/v1/responses` handling for Codex-style multi-turn tool loops
- canonical JSON normalization for streamed function-call arguments and follow-up tool-call inputs

The most reliable state snapshot is `docs/CHECKPOINT.md`. It records:

- deterministic local suite in this workspace: `178 passed, 29 skipped`
- scripts for start/stop/restart/status and e2e orchestration
- `ROUTER_CLASSIFIER_ENABLED=0` by default because the LLM classifier adds 20-90s latency per request
- isolated-port startup smoke verified
- deployed-instance smoke on the production port verified for root, health, version, models, `/api/chat` non-stream, `/api/chat` stream, and `/v1/responses`
- a live Codex-style multi-turn `/v1/responses` tool loop now completes without the earlier second-turn native Ollama `400`

The repo should no longer be described as "stub-only". A transport-unavailable
stub mode still exists as a fallback path, but the normal code path uses the
real transport when LiteLLM is importable.

**Endpoint status**

- `/`, `/api/tags`, `/api/version`, `/api/ps`, `/api/health`, `/v1/models`, `/dashboard`: implemented
- `/api/chat`, `/api/generate`: implemented for non-streaming and NDJSON streaming
- `/v1/responses`: implemented for non-streaming and SSE streaming

---

## Remaining Work: Phases 4-9

Phase numbering is preserved from the original plan for continuity. The main
remaining work is now production hardening and cutover readiness, not core
endpoint extraction.

---

### Phase 4 — State, Metrics & Dashboard Hardening

#### 4A. Concurrency Testing

- **What**: Add tests for `ActiveModelTracker`, `ResponseStore`, `BackendHealthStore` under concurrent access
- **Current state**: Completed targeted concurrency tests for active model tracking, bounded response-store writes, and stream/non-stream backend health isolation. Large-soak load testing is still optional follow-up work.

#### 4B. Response Store DB Integration

- **What**: Wire `ResponseStore` to `EventSink` for persistence (already partially done: `router_state.responses._db_sink = metrics` in main.py)
- **Tests**: Round-trip: put → get via DB, not just in-memory
- **Current state**: A DB-backed round-trip regression test now exists. Additional retention/pruning integration coverage would still be useful.

#### 4C. Dashboard Template Extraction

- **What**: Move inline HTML from `app/dashboard.py` to `templates/dashboard.html`
- **Current state**: All HTML is inline Python strings with XSS escaping via JS `esc()` function
- **Why**: Maintainability, easier auditing of escaping

#### 4D. Dashboard Metric Corrections

- **What**: Verify rate calculations and fallback counters match operator expectations under real traffic
- **Current state**: `DashboardQueryService` now tracks request starts, cloud fallback attempts, cloud-unavailable events, and local requeues. A live-traffic audit is still useful before declaring the dashboard finished.

#### 4E. Error Field Length Caps

- **What**: Cap length of error strings and user-supplied fields before persistence or rendering
- **Current state**: Not implemented

---

### Phase 5 — Transport Hardening

#### 5A. Blocking I/O Isolation

- **What**: Wrap all `router.completion()` calls in `asyncio.to_thread()` or use async client
- **Current state**: Non-streaming transport calls already route through `transport.completion()` and use `asyncio.to_thread()`. Streaming works through a synchronous iterator path and still needs explicit disconnect/cancellation review.

#### 5B. Timeout & Cancellation

- **What**: Add explicit timeouts to all backend calls, with proper cleanup on cancellation
- **Current state**: Timeout/error cleanup and early stream close cleanup now have targeted regression coverage in `tests/test_ollama_api.py`. Local backends now use a configurable wait budget before cloud fallback, cloud-unavailable fallback can requeue locally with a separate long budget, and generation failures can be excluded from backend-health penalties. A true live HTTP disconnect check still needs to be exercised in staging.

#### 5C. Streaming Robustness

- **What**: Handle client disconnect, upstream timeout, and partial output during streaming
- **NDJSON framing**: Ensure proper newline-delimited JSON
- **SSE framing**: Ensure proper `event:` / `data:` formatting
- **Current state**: NDJSON and SSE are implemented and exercised by tests. NDJSON timeout, partial-output, and cleanup behavior are now covered directly; full deployed-server disconnect behavior still needs backend-enabled validation.

---

### Phase 6 — Integration & Contract Tests

#### 6A. End-to-End Route Contract Tests

- **What**: Test full request→response flow with a fake backend
- **Scenarios**: code routing, general routing, smart trigger, complexity escalation, context overflow, backend failure+fallback, tool calls

#### 6B. Streaming Contract Tests

- **What**: Validate NDJSON stream format for `/api/chat` and SSE format for `/v1/responses`
- **Scenarios**: normal completion, tool calls, error during stream, client disconnect
- **Current state**: Helper-level NDJSON timeout and cleanup regressions are now covered. `/v1/responses` now has targeted regressions for streamed function-call argument normalization and multi-turn tool-loop state preservation. Full end-to-end disconnect coverage remains follow-up work.

#### 6C. Persistence Integration Tests

- **What**: Verify metrics DB writes, response store persistence, dashboard query accuracy
- **Current state**: Response-store DB round-trip coverage is now in place. Dashboard-query and retention-path verification remain.

---

### Phase 7 — Production Cutover

#### 7A. Entry Point Script

- **What**: Create `router-ollama/run.py` or console script entry point that calls `uvicorn app.main:app`
- **Current state**: `app = create_app()` at module level in `main.py`

#### 7B. Smoke Test Against Live Backends

- **What**: Start the app with real config, verify connectivity to local Ollama and cloud API
- **Current state**: Startup on an isolated port is verified, startup probes execute against a lightweight configurable endpoint, and a deployed-instance smoke on the production port has succeeded for the core health and request paths. The remaining live-routing gate is targeted validation of the cloud-unavailable local requeue path and its dashboard counters under real failure conditions.

#### 7C. Cutover Documentation

- **What**: Document rollback procedure, env vars, and operational runbook
- **Current state**: Initial cutover/rollback runbook now lives in `docs/CUTOVER_RUNBOOK.md`. It still needs to be executed and annotated with environment-specific commands during the real cutover rehearsal.

---

## Known Issues & Technical Debt

| Issue | Severity | Notes |
|-------|----------|-------|
| Classifier adds 20-90s latency per request | High | See Phase 8 refactor plan below |
| Dashboard HTML inline in Python | Low | Works but hard to maintain |
| No error field length caps | Low | Potential DoS vector on persistence |
| Cloud-unavailable local requeue still needs a live failure-path rehearsal | Medium | Basic deployed smoke is green, but the long-budget local requeue path and its counters still need operator validation |
| Fallback dashboard counters still need a real-traffic audit | Medium | Functional routing is covered and request counting is fixed, but operator validation against production traffic is still needed |
| Full Codex request-surface support is still incomplete | Medium | Current tool-loop paths are fixed, but broader `/v1/responses` compatibility still needs deliberate coverage beyond the observed failures |

---

### Phase 8 — Classifier Efficiency Refactor

**Problem**: The LLM classifier currently adds 20-90 seconds to every request. It
calls `transport.completion()` synchronously on a local backend, which blocks the
request pipeline and makes streaming and non-streaming endpoints equally slow. E2E
tests showed average classifier latency of ~27.6s, with outliers up to 93.3s.

**Current state**: `ROUTER_CLASSIFIER_ENABLED` defaults to `"0"` (disabled) as of
2026-04-27. Deterministic routing via `choose_model()` works without the classifier,
but lacks prompt-type awareness (code vs math vs legal escalation to cloud).

#### 8A. Pre-classification Heuristic (Fast Path)

- **What**: Enhance `preclassify()` in `app/classifiers.py` to produce routing hints
  based on keyword/pattern matching alone, without calling an LLM.
- **Current**: `preclassify()` is wired into `choose_model()`, but today it primarily provides a strong code-domain fast path rather than full prompt-type routing.
- **Target**: `preclassify()` result feeds into `choose_model()` as a lightweight
  classifier signal. Code/math/legal keywords → cloud escalation, general → local.
- **Latency**: <1ms (no LLM call).
- **Files**: `app/classifiers.py`, `app/routing.py`, `app/ollama_api.py`

#### 8B. Asynchronous Background Classifier

- **What**: Run the LLM classifier asynchronously after the initial routing decision,
  so the first token arrives before classification completes.
- **Mechanism**: Start with heuristic routing, stream response immediately. If
  classifier result arrives and differs from heuristic, record for cache but don't
  interrupt the in-flight response.
- **Benefit**: Eliminates classifier latency from the critical path.
- **Files**: `app/routing.py`, `app/ollama_api.py`

#### 8C. Classifier Request Batching & Deduplication

- **What**: If multiple requests for the same prompt text arrive concurrently, run
  the classifier once and share the result.
- **Mechanism**: In-flight dedup map (keyed on prompt hash) with `asyncio.Event`.
- **Files**: `app/classifiers.py`, `app/routing.py`

#### 8D. Smaller/Faster Classifier Model

- **What**: Replace `qwen3.6:27b` (27B params) with a smaller model (e.g. `qwen3:0.6b`)
  for classification, or use a distilled classifier that runs locally in <2s.
- **Config**: Already has `ROUTER_HF_TOKENIZER_QWEN` pointing at `Qwen/Qwen3-0.6B`.
- **Files**: `app/config.py`, `app/routing.py`

#### 8E. Classifier Caching Improvements

- **What**: Increase default TTL from 120s, add warm-up pre-population from frequent
  prompt patterns, and add cache-hit metrics to the dashboard.
- **Current**: `ClassifierCache` with TTL=120s, max=4096 entries.
- **Files**: `app/classifiers.py`, `app/metrics.py`, `app/dashboard.py`

---

### Phase 9 — Full Codex Request-Surface Support

**Problem**: Current Codex compatibility is materially better, but still reflects
a sequence of targeted fixes around the specific live failures we observed. The
router needs an explicit compatibility layer for the full `/v1/responses`
surface Codex uses, rather than continued piecemeal patching.

**Current state**: Single-turn `/v1/responses`, multi-turn tool loops using
`function_call` and `function_call_output`, and streamed function-call argument
normalization are working. Broader request-field coverage and future-surface
handling still need a deliberate plan.

#### 9A. Capture And Freeze The Real Codex Surface

- **What**: Collect and sanitize real Codex request/response fixtures, including
  multi-turn tool loops, retries, and failure paths where possible.
- **Deliverable**: checked-in fixtures plus a request/response matrix.

#### 9B. Introduce A Typed Responses IR

- **What**: Normalize `/v1/responses` payloads into typed internal objects before
  routing or backend translation.
- **Deliverable**: one stable intermediate representation for Responses input and output.

#### 9C. Separate Parsing, Normalization, And Transport Translation

- **What**: Split the current mixed adapter logic into explicit phases so native
  Ollama quirks and outward-facing OpenAI compatibility are isolated.
- **Deliverable**: clearer adapter boundaries and fewer cross-cutting patches.

#### 9D. Preserve Unknown And Future-Surface Fields Safely

- **What**: Define a policy for supported, passthrough, ignored, and unsupported
  fields and emit diagnostics when fields are dropped or normalized.
- **Deliverable**: intentional handling of future Codex surface changes.

#### 9E. Expand Streaming Lifecycle Parity

- **What**: Validate event order and payload shape for item creation,
  in-progress status, tool-call lifecycle, argument delta/done, completion, and error paths.
- **Deliverable**: a documented SSE contract aligned with Codex expectations.

#### 9F. Build Fixture-Driven Compatibility Tests

- **What**: Replay real sanitized Codex fixtures through the ASGI app and assert
  normalized request shape, backend payloads, SSE sequences, and non-stream shapes.
- **Deliverable**: compatibility tests that reflect real traffic rather than only hand-written regressions.

#### 9G. Add Focused Responses Observability

- **What**: Add metrics or diagnostics for request-shape classes, unknown item
  types, normalization fallbacks, and dropped fields.
- **Deliverable**: live Codex failures become diagnosable without repeated manual log archaeology.

---

## File Inventory

### Source (Archive)
- `archive/2026-04-25-router-ollama.py` — 3,339 lines, authoritative behavioral baseline

### Extracted Modules
- `app/__init__.py`
- `app/config.py`
- `app/schemas.py`
- `app/tokens.py`
- `app/classifiers.py`
- `app/routing.py`
- `app/state.py`
- `app/backends.py`
- `app/truncation.py`
- `app/metrics.py`
- `app/ollama_api.py`
- `app/responses_api.py`
- `app/dashboard.py`
- `app/main.py`

### Tests
- `tests/conftest.py` — httpx AsyncClient fixture, test config factory
- `tests/test_config.py`
- `tests/test_schemas.py`
- `tests/test_tokens.py`
- `tests/test_classifiers.py`
- `tests/test_routing.py`
- `tests/test_state.py`
- `tests/test_backends.py`
- `tests/test_truncation.py`
- `tests/test_metrics.py`
- `tests/test_ollama_api.py` — non-stream fallback, stream timeout/cleanup regressions
- `tests/test_endpoints.py` — smoke tests for all endpoints

### Documentation
- `docs/MASTER_PLAN.md` — High-level phases and objectives
- `docs/ARCHITECTURE.md` — Module responsibilities and data flow
- `docs/CODEX_EXECUTION_PLAN.md` — Workstream breakdown
- `docs/CODEX_COMPAT_PLAN.md` — Deliberate plan for full Codex `/v1/responses` compatibility
- `docs/TEST_STRATEGY.md` — Test categories and regression cases
- `docs/CHECKPOINT.md` — Session resume checkpoint (to be updated)
- `docs/BUILD_PLAN.md` — This file

---

## Resumability Notes

Each phase is designed to be completable in a single Codex session. To resume:

1. Read `docs/CHECKPOINT.md` for the last completed step.
2. Read `docs/BUILD_PLAN.md` (this file) for the full task breakdown.
3. Read the relevant source module and its archive reference.
4. Write code + tests, run `cd /usr/local/bin/router-ollama && .venv/bin/python -m pytest tests/ -v`.
5. Update `docs/CHECKPOINT.md` with completed work.

### Environment

- **Python**: 3.12.3 (system `/usr/bin/python3`)
- **Venv**: `/usr/local/bin/router-ollama/.venv/` — bootstrapped from vllm venv's site-packages via `.pth` file
- **Test runner**: `.venv/bin/python -m pytest tests/ -v`
- **Key deps**: fastapi, uvicorn, pydantic, httpx, pytest, pytest-asyncio (all available)
- **No internet**: Cannot `pip install` new packages
- **litellm**: Available via `.pth` bootstrap from the production venv and wired into the modular app when importable

### Test Command

```bash
cd /usr/local/bin/router-ollama
.venv/bin/python -m pytest tests/ -v
```
