# Target Architecture

## Design Goals

- Separate policy from transport.
- Separate durable persistence from runtime caches.
- Make pure logic easy to unit test.
- Keep route handlers thin and predictable.
- Allow future multi-worker or externalized state without rewriting endpoints.

## Module Responsibilities

### `app/config.py`

- Parse and validate environment variables.
- Build typed settings objects.
- Define model registry and feature flags.
- Normalize provider-specific configuration.

### `app/schemas.py`

- Keep request/response models in one place.
- Separate transport schemas from internal domain models when helpful.

### `app/classifiers.py`

- Deterministic pre-classification
- LLM classifier prompt construction
- classifier output normalization
- classifier cache policy interfaces

### `app/routing.py`

- Main routing decision orchestration
- context escalation ordering
- complexity and override handling
- semantic routing policy and trace/debug output

### `app/tokens.py`

- cheap token estimation
- optional high-cost tokenization
- token debug info
- tokenizer lifecycle management

### `app/truncation.py`

- context budgeting
- tail retention policy
- dropped-history summarization
- truncation debug output

### `app/backends.py`

- backend health records
- probe logic
- failure recording
- runtime retry fallback selection
- active backend selection

### `app/state.py`

Recommended boundary types:

- `ActiveModelTracker`
- `ClassifierCache`
- `TokenCountCache`
- `ResponseStore`
- `BackendHealthStore`

Important rule:

- endpoint and routing code should not manipulate raw shared dictionaries directly

### `app/metrics.py`

Recommended boundary types:

- `EventSink`
- `MetricsRepository`
- `DashboardQueryService`
- `ResponseRepository`

Recommended near-term persistence design:

- SQLite remains the first durable backend
- all SQL stays inside one module boundary
- retention/pruning is explicit
- payload size limits are enforced before persistence

Recommended longer-term direction:

- keep repository interfaces narrow enough to support a different backing store

### `app/ollama_api.py`

- native Ollama route handlers
- NDJSON stream adaptation
- request-to-domain translation

### `app/responses_api.py`

- OpenAI-compatible route handlers
- SSE adaptation
- output item and tool event translation

### `app/dashboard.py`

- dashboard view-model building
- route handlers only
- no raw HTML string interpolation of unescaped values

## State And Metrics Redesign

## Current Problem

The current file mixes:

- in-memory runtime state
- cache eviction
- response persistence
- metrics writes
- metrics queries
- dashboard rendering

This creates tight coupling, makes concurrency harder to reason about, and
limits scalability.

## Recommended Boundary

### Runtime State

Runtime state should contain only short-lived process-local concerns:

- active request counts
- recent response cache
- backend health cooldowns
- classifier and token caches

Runtime state should be:

- thread-safe
- intentionally bounded
- replaceable in tests

### Durable Metrics And Responses

Durable persistence should be managed separately:

- event log writes
- response archival
- dashboard and reporting queries
- retention and pruning

This split improves:

- correctness under concurrency
- testability
- ability to evolve beyond a single process

## Data Flow

1. Request enters transport handler.
2. Request is normalized into internal models.
3. Routing policy produces a route decision and trace info.
4. Backend execution runs through a backend service boundary.
5. Runtime state is updated through store objects.
6. Metrics are emitted through an event sink.
7. Transport serializer formats Ollama or OpenAI-compatible output.

## Security And Reliability Rules

1. Escape all dashboard-rendered content.
2. Cap logged payload sizes.
3. Redact or suppress sensitive content where appropriate.
4. Avoid blocking I/O directly in async endpoints.
5. Keep retries explicit and observable.

