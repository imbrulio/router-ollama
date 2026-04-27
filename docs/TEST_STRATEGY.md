# Test Strategy

## Current Status (2026-04-27)

- deterministic suite currently passes in this workspace: `178 passed, 29 skipped`
- targeted regression coverage now exists for:
  - non-stream fallback health-bucket selection
  - NDJSON timeout/error cleanup
  - early stream-close cleanup
  - local-timeout direct fallback to cloud
  - cloud-unavailable local requeue with a long local wait budget
  - lightweight backend probe behavior
  - concurrent active-model and response-store access
  - backend health isolation by stream mode
  - response-store DB-backed round trips
  - dashboard fallback metrics and request counting
  - streamed function-call argument normalization to canonical JSON
  - defensive normalization of Python-literal tool-argument strings on follow-up `/v1/responses`
  - multi-turn structured `function_call` and `function_call_output` preservation for Codex-style loops
- a deployed-instance smoke on the production port has succeeded for health,
  non-stream chat, stream chat, and `/v1/responses`
- remaining pre-cutover validation is mostly environment-dependent:
  - rollback rehearsal using `docs/CUTOVER_RUNBOOK.md`
  - cloud-unavailable local requeue rehearsal against real backends
  - deeper deployed-server disconnect and stream-edge validation beyond the basic smoke
  - broader Codex request-surface replay coverage beyond the currently validated tool-loop path

## Goals

- preserve behavior where it is intentional
- expose behavior drift where it is accidental
- make risky refactors safe
- validate both correctness and operational reliability

## Test Categories

### Unit Tests

Scope:

- token estimation and tokenizer fallback behavior
- classifier output normalization
- deterministic preclassifier heuristics
- context escalation
- backend fallback selection
- cache eviction logic
- dashboard metric calculations

### Contract Tests

Scope:

- `/api/chat` request and response format
- `/api/generate` translation to chat flow
- `/api/tags`
- `/api/ps`
- `/api/version`
- `/v1/models`
- `/v1/responses`

Validate:

- response status codes
- payload shape
- tool-call representation
- error normalization

### Streaming Tests

Scope:

- NDJSON stream framing for Ollama routes
- SSE framing for OpenAI-compatible routes
- idle timeout handling
- final completion events
- streamed tool-call events
- partial-output accumulation

### Integration Tests

Scope:

- end-to-end route selection with fake backends
- truncation plus summarization flows
- local-backend failure then fallback
- context overflow escalation
- metrics emission and persistence

### Persistence Tests

Scope:

- SQLite schema creation
- inserts and fetches
- response store reads/writes
- retention/pruning
- dashboard query correctness

### Security Tests

Scope:

- dashboard escaping of untrusted content
- logged payload truncation
- handling of malformed upstream responses

### Performance And Reliability Tests

Scope:

- repeated classifier cache hits
- repeated token cache hits
- concurrency behavior for runtime state
- load-balancing behavior for local backends
- non-blocking behavior on hot paths where practical

## Required Phase Gates

### Before Pure Extractions

- baseline route contract tests in place

### Before Routing Changes

- route-decision tests for:
  - code
  - legal
  - general
  - long-context
  - smart trigger
  - backend overload

### Before State/Metrics Refactor

- persistence tests in place
- active-state concurrency tests in place

Status: met

### Before Cutover

- full suite green
- smoke test against the new entrypoint green
- documented rollback steps reviewed

Status:

- full suite green: met
- documented rollback steps: met (`docs/CUTOVER_RUNBOOK.md`)
- smoke test against the new entrypoint: met
- cloud-unavailable requeue rehearsal: still requires an intentional live failure-path test

## Suggested Test File Layout

```text
tests/
  test_config.py
  test_tokens.py
  test_classifiers.py
  test_routing.py
  test_truncation.py
  test_backends.py
  test_metrics.py
  test_dashboard.py
  test_ollama_api.py
  test_responses_api.py
  test_streaming.py
```

## Priority Regression Cases

1. Current routing dead-code regression is detected automatically.
2. Client `options` do not wipe out `num_ctx` unexpectedly.
3. Dashboard success/error calculations are correct.
4. Dashboard cannot execute injected HTML or script content.
5. Streaming OpenAI-compatible tool calls are preserved.
6. Backend failure causes the intended fallback behavior.
7. Cloud fallback failure requeues to the least-active healthy local backend when enabled.
8. Production smoke increments request counts without unexpected fallback events.
9. Multi-turn Codex `/v1/responses` tool loops preserve structured tool-call state and emit JSON-safe function-call arguments.
