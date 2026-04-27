# Codex Compatibility Plan

## Purpose

Move `/v1/responses` support from reactive bug-fix patches to a deliberate
compatibility layer for the full Codex request surface.

The immediate multi-turn tool-loop failures are now fixed, but the current
implementation still reflects a sequence of targeted hardening patches. This
plan defines how to turn that into an explicit contract with stable adapters,
fixture-driven tests, and clearer observability.

## Current State

What is already working in the modular router:

- single-turn `/v1/responses` requests
- multi-turn tool loops using `function_call` and `function_call_output`
- streamed function-call arguments normalized to canonical JSON before they are
  emitted back to clients
- defensive normalization of Python-literal argument strings on follow-up
  Responses inputs before native Ollama translation
- targeted regressions for the concrete failure modes observed during live Codex
  testing

What is still incomplete:

- the full Codex request-field inventory is not yet frozen
- richer Responses item types are only partially modeled
- unknown or future Codex fields are not yet handled through an explicit policy
- the SSE lifecycle is tested for known tool-loop shapes, not yet for the full
  observed Codex surface

## Goals

1. Define the actual Codex contract used in practice.
2. Preserve structured state across turns without ad hoc field handling.
3. Make unknown and future-surface fields safe and diagnosable.
4. Replace one-off regressions with fixture-driven compatibility tests.
5. Make live Codex failures easy to explain from logs and metrics.

## Non-Goals

- no full router rearchitecture before compatibility work starts
- no speculative support for unrelated clients beyond the Codex surface we can verify
- no coupling of this work to classifier or dashboard redesign

## Workstreams

### 1. Capture The Real Codex Surface

- inventory request fields Codex actually sends on `/v1/responses`
- inventory SSE event types and payload shapes Codex expects back
- collect sanitized fixtures for:
  - plain text turns
  - single-tool turns
  - multi-tool turns
  - multi-turn follow-ups with `function_call` and `function_call_output`
  - interruption, retry, and failure paths when reproducible

Deliverable:
- a checked-in request/response matrix and sanitized fixture set

### 2. Introduce A Typed Responses Intermediate Representation

- define typed internal models for:
  - responses input items
  - assistant messages
  - tool calls
  - tool outputs
  - reasoning/content parts
- normalize raw incoming payloads into this IR before any routing or backend
  translation happens

Deliverable:
- one clear internal representation for Responses requests and streaming output

### 3. Separate Translation Boundaries

- split the current mixed logic into explicit layers:
  - request parsing
  - IR normalization
  - native Ollama translation
  - OpenAI-compatible response emission
- keep backend-translation quirks out of the outward-facing Responses adapter

Deliverable:
- adapters with explicit responsibilities and fewer cross-cutting fixes

### 4. Define An Unknown-Field Policy

- classify fields as:
  - supported
  - passthrough
  - ignored intentionally
  - unsupported but warn-worthy
- add diagnostics whenever fields or item types are dropped or normalized

Deliverable:
- intentional behavior for future Codex fields instead of silent loss

### 5. Expand Streaming Lifecycle Parity

- verify event order and payload shape for:
  - response creation
  - in-progress status
  - assistant item lifecycle
  - function-call item lifecycle
  - argument delta/done events
  - completion and error events

Deliverable:
- a documented SSE lifecycle contract aligned with what Codex expects

### 6. Build Fixture-Driven Compatibility Tests

- replay captured Codex fixtures against the ASGI app
- assert:
  - normalized request shape
  - backend payload shape
  - SSE event sequence
  - non-stream response shape
- keep the current narrow regressions, but make fixtures the primary safety net

Deliverable:
- compatibility tests that reflect real Codex traffic, not just hand-written unit cases

### 7. Add Focused Observability

- add counters or diag events for:
  - request-shape classes
  - unknown item types
  - normalization fallbacks
  - dropped fields
  - unsupported tool-loop structures

Deliverable:
- logs and metrics that explain Codex failures without repeated manual archaeology

## Suggested Implementation Order

1. Capture and sanitize real Codex fixtures.
2. Add a request/response matrix doc for the observed surface.
3. Introduce the typed Responses IR.
4. Move translation logic behind explicit adapters.
5. Expand SSE lifecycle parity tests from the fixtures.
6. Add observability for unsupported or normalized shapes.
7. Validate against live Codex flows and close the remaining gaps.

## Definition Of Done

- the Codex request fields and item types we observe are inventoried
- structured multi-turn state is preserved through a typed IR
- streamed and non-streamed Responses behavior matches the documented contract
- unknown fields are handled intentionally rather than accidentally
- fixture-driven compatibility tests cover the real observed Codex surface
- live Codex smoke no longer depends on one-off manual diagnosis to explain failures
