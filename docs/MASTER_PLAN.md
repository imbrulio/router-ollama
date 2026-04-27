# Master Plan

## Objective

Refactor the current Ollama router from a single monolithic script into a
modular, testable, production-ready application rooted at
`/usr/local/bin/router-ollama`, while leaving the existing production files in
their current directories untouched.

## Outcomes

The migration should deliver:

- a maintainable module structure
- a stable production entrypoint in the new project
- restored routing correctness
- comprehensive automated testing
- stronger protocol compatibility across Ollama and OpenAI-style endpoints
- safer observability and dashboard behavior
- redesigned state and metrics boundaries for better reliability and scalability

## Non-Goals

- Immediate replacement of every implementation detail with a new architecture
- Introducing distributed infrastructure before interfaces and tests exist
- Rewriting all behavior before parity is established

## Current Risks To Address

1. Routing behavior has drifted from the file’s documented intent.
2. Multiple concerns are tightly coupled in one file.
3. Request option merging may break effective context configuration.
4. Dashboard metrics and HTML rendering need correctness and security work.
5. Blocking I/O exists inside async request paths.
6. Global state and metrics persistence are not cleanly separated.
7. Compatibility behavior, especially streaming and tool-calling, needs explicit tests.

## Target Project Structure

```text
router-ollama/
  app/
    main.py
    config.py
    state.py
    schemas.py
    routing.py
    classifiers.py
    tokens.py
    truncation.py
    backends.py
    metrics.py
    ollama_api.py
    responses_api.py
    dashboard.py
  templates/
  static/
  tests/
  docs/
  archive/
  router_ollama.py
```

## Phases

### Phase 0: Baseline Capture And Safety Net

Goals:

- copy current router snapshots into this repository
- document known issues and desired architecture
- define the cutover strategy
- add baseline behavioral tests against the current implementation where feasible

Exit criteria:

- archived baselines are present
- planning docs are committed
- initial test inventory exists

### Phase 1: Test Harness And Parity Targets

Goals:

- build a test harness around request handlers and protocol adapters
- define golden behaviors for:
  - `/api/chat`
  - `/api/generate`
  - `/api/tags`
  - `/api/ps`
  - `/api/version`
  - `/v1/models`
  - `/v1/responses`
- capture baseline expectations for:
  - non-streaming text responses
  - streaming NDJSON behavior
  - streaming SSE behavior
  - tool-call translation
  - error handling
  - context escalation
  - truncation and summarization

Exit criteria:

- core API parity tests exist
- known deviations are documented
- regressions can be detected automatically

### Phase 2: Extract Pure Logic Modules

Goals:

- move pure logic out of the monolith first:
  - token counting
  - classifier normalization
  - preclassification heuristics
  - context escalation
  - response text extraction
  - request normalization
- keep behavior stable while improving local testability

Exit criteria:

- extracted modules have unit tests
- no behavior regressions in parity suite

### Phase 3: Restore And Clarify Routing Semantics

Goals:

- rewire `preclassify()` and `classify_prompt()` into the real request path
- define the routing decision order explicitly
- turn feature toggles into validated config
- restore or intentionally retire dead features with documentation

Recommended decision order:

1. explicit internal override if enabled
2. explicit smart-model trigger phrase
3. deterministic preclassification
4. cached LLM classification
5. complexity and long-context routing
6. local backend selection
7. context overflow escalation
8. runtime fallback after backend failure

Exit criteria:

- routing behavior matches documented policy
- tests cover code, legal, general, large-context, and failure paths

### Phase 4: State And Metrics Boundary Redesign

Goals:

- define clear interfaces for:
  - active request/accounting state
  - backend health state
  - classifier/token caches
  - response store
  - event logging
  - metrics persistence
- isolate in-process caches from durable persistence
- support future movement from local SQLite to a service-backed or multi-process-safe store

Target design:

- `state.py`
  - in-memory runtime state only
  - thread-safe interfaces
  - small focused store classes
- `metrics.py`
  - event sink interface
  - SQLite implementation first
  - retention and pruning policy
  - dashboard query interface
- request handlers depend on interfaces, not raw globals

Exit criteria:

- raw module globals are reduced or eliminated behind abstractions
- metrics and state can be tested independently

### Phase 5: Transport And Endpoint Refactor

Goals:

- split endpoint handlers from routing logic
- isolate Ollama-native formatting from OpenAI-compatible formatting
- make stream adapters independently testable
- remove blocking I/O from async routes where practical

Key changes:

- move transport-specific serialization into dedicated modules
- use `asyncio.to_thread()` or async clients for blocking calls
- ensure proper stream timeout and cleanup semantics

Exit criteria:

- route handlers are thin orchestration layers
- blocking operations are isolated
- transport tests pass for both NDJSON and SSE

### Phase 6: Dashboard And Observability Hardening

Goals:

- correct dashboard calculations
- move embedded HTML/CSS/JS into `templates/` and `static/`
- escape all user- or backend-supplied content
- introduce retention, payload size bounds, and redaction policy

Exit criteria:

- dashboard metrics are correct
- stored XSS risk is addressed
- observability policy is documented

### Phase 7: Production Cutover From New Directory

Goals:

- run the new project from `/usr/local/bin/router-ollama`
- preserve the old deployment as rollback-only
- validate live parity under production-like load

Cutover steps:

1. stage and run parity tests locally
2. run smoke tests against the new project entrypoint
3. compare routing and metrics behavior on representative traffic
4. switch the production service to the new entrypoint
5. monitor latency, error rate, and fallback behavior
6. keep rollback procedure ready

Exit criteria:

- new project is the live production source
- rollback procedure is documented and tested

## Future Opportunities

These are intentionally not phase-1 requirements, but the new design should
make them possible:

- external cache/state backends for multi-worker deployments
- background summarization and offline analysis pipelines
- richer policy engine for routing and spend control
- structured event schemas and analytics export
- pluggable dashboard backends
- stronger admission control and backpressure mechanisms
- canary routing and shadow traffic validation

## Critical Guardrails

1. Do not modify the original production files in place.
2. Keep every refactor phase shippable or at least revertible.
3. Land tests before behaviorally risky extractions when possible.
4. Treat protocol compatibility as a contract, not an implementation detail.
5. Prefer explicit interfaces over shared mutable globals.

