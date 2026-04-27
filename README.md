# router-ollama

New refactor target for the Ollama router currently running from `/usr/local/bin/liteLLM/router-ollama.py`.

This repository is intentionally set up as a staged migration project:

- The current production router remains untouched in its existing location.
- Historical router snapshots live under `archive/`.
- The new codebase is organized for incremental extraction, testing, and cutover.
- Planning documents are written for agentic execution by Codex, with explicit phases, dependencies, and exit criteria.

## Current Status

This repository is now a working modular router implementation, not just a scaffold.
The codebase has been split into app modules, wired into a FastAPI entrypoint,
and covered by unit, contract, and live e2e tests.

As of 2026-04-27:

- the modular app serves the Ollama-style and OpenAI-style endpoint surface
- LiteLLM transport is wired into the request path
- the non-stream fallback health-bucket regression has been fixed
- local backend health now uses lightweight HTTP probes instead of heavyweight generation calls
- local routing now sends requests to the healthy local backend with the fewest active connections, using least-recently-used as the tie-breaker
- slow local generations now fall back to cloud after a configurable local wait budget instead of poisoning backend health
- if cloud fallback is unavailable, the router can requeue the request back to a local backend with a separate configurable long wait budget
- dashboard metrics now track request starts, cloud fallback attempts, cloud-unavailable events, and local requeues
- targeted hardening tests now cover streaming timeout cleanup, early stream close cleanup, cloud-unavailable local requeue, concurrent state access, and response-store persistence round trips
- `/v1/responses` tool-loop handling has been hardened for live Codex traffic, including multi-turn function-call and function-call-output flows
- streamed function-call arguments are now normalized to canonical JSON before they are sent back to clients
- follow-up Responses input now defensively normalizes Python-literal tool-argument strings before forwarding them to native Ollama backends
- startup scripts and live e2e test helpers exist under `scripts/`
- the deterministic local suite currently passes in this workspace (`178 passed, 29 skipped`); live e2e remains environment-dependent
- an isolated-port startup smoke has been verified locally
- a deployed-instance smoke on the production port succeeded for `/`, `/api/health`, `/api/version`, `/v1/models`, `/api/chat` non-stream, `/api/chat` stream, and `/v1/responses`
- a live multi-turn Codex-style `/v1/responses` tool loop has now been validated in this repo's current code path

This repo is still a migration project rather than the declared production source
of truth. It looks suitable for staging, shadow traffic, and careful cutover
validation, but the docs and code still track a small set of remaining hardening
and cutover tasks before it should fully replace the existing router.

The goals remain:

- clearer ownership boundaries
- safer routing behavior
- better observability
- more reliable state and metrics handling
- a cleaner cutover path

## Current Layout

```text
router-ollama/
  app/
  archive/
  docs/
  scripts/
  tests/
  pyproject.toml
  README.md
  router_ollama.py
```

## Key Documents

- `docs/MASTER_PLAN.md`: end-to-end migration and maintainability plan
- `docs/ARCHITECTURE.md`: target module boundaries and state/metrics redesign
- `docs/CODEX_EXECUTION_PLAN.md`: Codex-oriented phased task breakdown
- `docs/CODEX_COMPAT_PLAN.md`: plan for full Codex request-surface support
- `docs/TEST_STRATEGY.md`: comprehensive testing strategy and gates
- `docs/CUTOVER_RUNBOOK.md`: cutover, validation, and rollback procedure
- `archive/README.md`: provenance of archived baseline files

## Migration Principles

1. Keep the current production files untouched.
2. Work from copied baselines inside this repository.
3. Add tests before or alongside each extraction.
4. Prefer small, reversible phases over one-shot rewrites.
5. Treat routing correctness and protocol compatibility as top-priority gates.

## Readiness Summary

The current repo is much closer to production than the initial planning docs imply,
but it should not yet be described as fully cut over.

Remaining concerns are concentrated in:

- rollback rehearsal and environment-specific cutover annotations
- a small amount of end-to-end disconnect/live-stream edge-case validation beyond the basic deployed smoke
- final dashboard and observability polish
- operator validation of cloud-unavailable local requeue metrics under real failure traffic
- full Codex request-surface compatibility beyond the currently validated tool-loop paths
- classifier latency work if LLM-based prompt classification is to be re-enabled

## Routing And Health Defaults

The modular router now assumes that local Ollama backends may be slow without
being unhealthy.

- lightweight backend health probes default to `GET /api/version` via `ROUTER_BACKEND_PROBE_PATH`
- local requests use a configurable wait budget before cloud fallback, default `30s`, via `ROUTER_LOCAL_WAIT_TIMEOUT_BEFORE_CLOUD_SECONDS`
- cloud-unavailable fallback can requeue to the least-active healthy local backend with a separate configurable `300s` default budget via `ROUTER_LOCAL_REQUEUE_TIMEOUT_AFTER_CLOUD_FAILURE_SECONDS`
- local and cloud heavyweight request timeouts are configured separately with `ROUTER_LOCAL_NONSTREAM_TIMEOUT_SECONDS`, `ROUTER_LOCAL_STREAM_TIMEOUT_SECONDS`, `ROUTER_CLOUD_NONSTREAM_TIMEOUT_SECONDS`, and `ROUTER_CLOUD_STREAM_TIMEOUT_SECONDS`
- cloud-to-local requeue behavior is configurable with `ROUTER_CLOUD_FAILURE_REQUEUE_TO_LOCAL_ENABLED`
- local balancing strategy is configurable with `ROUTER_LOAD_BALANCE_STRATEGY`; the default strategy is least-active first
- active-threshold overflow-to-cloud behavior is optional and disabled by default; enable it with `ROUTER_ENFORCE_ACTIVE_THRESHOLD=1` if needed
- generation failures do not mark local backends unhealthy unless explicitly enabled with `ROUTER_BACKEND_GENERATION_FAILURES_AFFECT_HEALTH=1`
