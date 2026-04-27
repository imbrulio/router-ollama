# Codex Execution Plan

## Purpose

This plan is written for agentic execution by Codex. It breaks the migration
into bounded, testable units with dependencies and completion criteria.

## Execution Rules

1. Preserve existing production files and paths untouched.
2. Perform all new work inside `/usr/local/bin/router-ollama`.
3. Favor small patches with passing tests at each stage.
4. Do not combine structural refactors with behavior changes unless the phase
   explicitly calls for both.
5. Update the plan status after each completed phase.

## Workstream Order

### Workstream A: Baseline And Inventory

Tasks:

- verify archived snapshots
- document the current endpoint surface
- map current env vars and defaults
- inventory mutable global state
- inventory persistence tables and event types

Deliverables:

- environment variable inventory doc
- current endpoint contract matrix
- global state inventory

Dependencies:

- none

### Workstream B: Test Harness

Tasks:

- add pytest layout
- add request factory helpers
- add fake router/backend adapters
- add streaming test utilities
- add golden response fixtures

Deliverables:

- runnable test suite
- parity fixture set

Dependencies:

- Workstream A

### Workstream C: Pure Helper Extraction

Tasks:

- extract text/token helpers
- extract classifier output normalization
- extract preclassifier patterns
- extract context escalation helpers

Deliverables:

- unit-tested helper modules

Dependencies:

- Workstream B

### Workstream D: Routing Restoration

Tasks:

- define route-decision contract
- wire deterministic preclassification into route selection
- wire cached LLM classification into route selection
- add route trace objects for debugging and tests

Deliverables:

- tested routing service
- updated routing decision table

Dependencies:

- Workstream C

### Workstream E: State And Metrics Refactor

Tasks:

- introduce store classes and interfaces
- move raw globals behind abstractions
- isolate SQLite access in repository classes
- add retention/pruning hooks
- make dashboard query paths repository-backed

Deliverables:

- state service layer
- metrics repository layer

Dependencies:

- Workstream B

### Workstream F: Endpoint Extraction

Tasks:

- move Ollama handlers into `ollama_api.py`
- move OpenAI-compatible handlers into `responses_api.py`
- move dashboard handlers into `dashboard.py`
- keep `main.py` as wiring only

Deliverables:

- modular route handlers

Dependencies:

- Workstreams C, D, E

### Workstream G: Transport Hardening

Tasks:

- fix tool-call propagation in streaming SSE path
- validate NDJSON and SSE framing
- move blocking network/DB calls off hot async paths
- add timeout and cancellation coverage

Deliverables:

- production-hardened streaming behavior

Dependencies:

- Workstream F

### Workstream H: Dashboard Hardening

Tasks:

- correct rate calculations
- move template assets out of Python source
- ensure HTML escaping
- cap rendered error field lengths

Deliverables:

- safe dashboard implementation

Dependencies:

- Workstream E

### Workstream I: Cutover

Tasks:

- run full test suite
- run smoke tests on new entrypoint
- document operational runbook
- switch service entrypoint to new directory
- monitor rollback criteria

Deliverables:

- live production service from `/usr/local/bin/router-ollama`

Dependencies:

- all prior workstreams

## Suggested Codex Task Slices

These are intentionally scoped so they can be executed in separate turns.

1. Build test harness and baseline fixtures.
2. Extract and test token helpers.
3. Extract and test classifier helpers.
4. Implement typed config and model registry.
5. Introduce runtime state store objects.
6. Introduce metrics repository and dashboard query service.
7. Extract routing service and rewire decision flow.
8. Extract Ollama endpoint handlers.
9. Extract OpenAI-compatible response handlers.
10. Harden streaming tool-call translation.
11. Replace embedded dashboard HTML with template/static assets.
12. Run full regression suite and prepare cutover docs.

## Definition Of Done

The project is ready for production cutover when:

- the modular app serves the full endpoint surface
- parity tests pass
- routing behavior is documented and tested
- dashboard correctness and escaping issues are fixed
- state and metrics are cleanly separated
- rollback instructions are documented

