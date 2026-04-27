# Cutover Runbook

## Purpose

This runbook covers the final validation, cutover, and rollback procedure for
promoting `/usr/local/bin/router-ollama` to the live router entrypoint.

It assumes the legacy router in `/usr/local/bin/liteLLM/router-ollama.py`
remains available for immediate rollback.

---

## Preconditions

Before cutover:

1. Run the full local suite:

```bash
cd /usr/local/bin/router-ollama
.venv/bin/python -m pytest tests -q
```

2. Start the modular router on a non-production port:

```bash
cd /usr/local/bin/router-ollama
ROUTER_PORT=40123 bash scripts/start.sh
```

3. Verify basic process health:

```bash
cd /usr/local/bin/router-ollama
ROUTER_PORT=40123 bash scripts/status.sh
```

4. Run the live-router e2e helper in an environment that has access to the
configured local and cloud backends:

```bash
cd /usr/local/bin/router-ollama
ROUTER_BASE_URL=http://127.0.0.1:40123 bash scripts/run_e2e.sh --keep
```

5. Confirm:
- the app starts cleanly
- `/`, `/api/health`, `/api/tags`, `/api/version`, `/v1/models` respond
- lightweight backend probe endpoint responds on each configured local host
- at least one non-streaming chat request succeeds against a real backend
- at least one streaming request succeeds and closes cleanly
- at least one multi-turn `/v1/responses` tool loop succeeds with `function_call` and `function_call_output`
- dashboard metrics update after traffic
- at least one forced or observed cloud fallback is visible in metrics
- if cloud access is intentionally disabled during rehearsal, the router requeues to a healthy local backend using the configured long local budget

---

## Routing Behavior

The current production routing policy is local-first and least-active-first.

- Requests are routed to a healthy local backend before cloud unless the request
  is explicitly classified or configured to start on cloud.
- Among healthy local backends, the selector prefers the backend with the fewest
  active in-flight requests.
- If active counts are tied, the selector falls back to least-recently-used and
  then recent-success ordering.
- The default `ROUTER_ACTIVE_THRESHOLD=2` is advisory only. Because
  `ROUTER_ENFORCE_ACTIVE_THRESHOLD=0` by default, requests continue to route to
  local backends even when both local backends are already above the threshold.
- Local generation failures do not mark a backend unhealthy by default.
  Lightweight probe results drive backend health unless
  `ROUTER_BACKEND_GENERATION_FAILURES_AFFECT_HEALTH=1` is enabled.

Timeout and fallback behavior:

- Local requests use a configurable wait budget before cloud fallback. With the
  default `ROUTER_LOCAL_WAIT_TIMEOUT_BEFORE_CLOUD_SECONDS=30`, a request that
  starts on a local backend waits up to about 30 seconds before timing out and
  falling back to cloud.
- This `30s` value is a maximum local wait for the local-timeout-to-cloud path,
  not a minimum delay added to every cloud-served request.
- Requests that are routed directly to cloud, or reach cloud for some reason
  other than a local timeout, do not necessarily incur that `30s` delay.
- If cloud fallback is unavailable and
  `ROUTER_CLOUD_FAILURE_REQUEUE_TO_LOCAL_ENABLED=1`, the router can requeue the
  request once to the least-active healthy local backend using the separate
  `ROUTER_LOCAL_REQUEUE_TIMEOUT_AFTER_CLOUD_FAILURE_SECONDS` budget, which
  defaults to `300s`.
- For streaming requests, fallback only happens before any response data has
  been sent. The router does not splice a second backend into an already-started
  stream.

Concurrency expectations:

- As concurrency increases, the router continues admitting requests and spreads
  them across the healthy local backends on a best-effort least-active basis.
- Two near-simultaneous requests may still land on the same local backend before
  the second request observes the first request's active-count increment.
- When local backends are slow but healthy, tail latency rises first; only after
  the configured local wait budget is exhausted does timeout-driven cloud
  fallback occur.

---

## Cutover Steps

1. Freeze unrelated router changes.
2. Record the currently running legacy process, port, and environment.
3. Stop the legacy router only when rollback access is ready.
4. Start `router-ollama` with the production port and production environment.
5. Run immediate smoke checks:
   - `bash scripts/status.sh`
   - one `/api/chat` non-stream request
   - one `/api/chat` stream request
   - one single-turn `/v1/responses` request
   - one multi-turn `/v1/responses` request with `function_call` and `function_call_output`
   - confirm dashboard metrics show request-count growth with no unexpected
     cloud fallback or local requeue events during the basic smoke
6. Watch logs and dashboard metrics for elevated backend failures, cloud access failures, or repeated timeouts.
   Pay special attention to whether local requests are going to the least-active healthy local backend first, whether cloud fallback only happens after the configured local wait budget, and whether cloud-unavailable requests are requeued locally with the expected long budget.

---

## Rollback Triggers

Rollback immediately if any of the following happen after cutover:

- root or health endpoints fail
- real backend requests consistently fail or time out
- streaming responses stall or do not terminate cleanly
- fallback routing chooses unhealthy backends repeatedly
- dashboard metrics or persisted state show clear corruption

---

## Rollback Steps

1. Stop the modular router:

```bash
cd /usr/local/bin/router-ollama
bash scripts/stop.sh
```

2. Restart the legacy router from its known-good service definition or launch command.
3. Re-run the legacy smoke checks.
4. Preserve the modular router logs for postmortem analysis.
5. Do not reattempt cutover until the failure mode is explained and reproduced in staging.

---

## Current Status

As of 2026-04-27, the repo is ready for this runbook to be executed in a
backend-enabled environment.

What is already complete:

- non-stream fallback regression fixed
- lightweight backend probes and configurable local/cloud timeout knobs added
- local load balancing revised to prefer the least-active healthy backend with an LRU tie-breaker
- cloud-unavailable fallback can requeue locally with a separate configurable long wait budget
- dashboard metrics now capture request starts, cloud fallback attempts, cloud-unavailable events, and local requeues
- streaming timeout and early-close cleanup regression tests added
- concurrent state and backend health tests added
- response-store persistence round-trip test added
- `/v1/responses` tool loops now preserve structured `function_call` and `function_call_output` state across turns for live Codex traffic
- streamed function-call arguments now normalize to canonical JSON before being emitted back to clients
- deterministic local suite passing in this workspace: `178 passed, 29 skipped`
- production smoke after restart succeeded locally with `3` requests, `3`
  completions, `0` errors, `0` cloud fallbacks, and `0` local requeues
- a live Codex-style multi-turn `/v1/responses` tool loop has been validated on the current code path without the prior second-turn native Ollama `400`

What still requires a real environment:

- live stream validation through the deployed HTTP server
- verification that the configured local wait budget matches production latency expectations
- verification that cloud-unavailable local requeue metrics match observed traffic
- wider Codex request-surface validation beyond the currently fixed tool-loop path
- final cutover rehearsal on the production port
