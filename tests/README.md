# Tests

This directory now contains the working test suite for the modular router.

Current coverage includes:

1. unit tests for config, schemas, tokens, classifiers, routing, state, backends, truncation, and metrics
2. contract-style endpoint tests using `httpx` and an ASGI app fixture
3. live e2e tests against a running router instance
4. targeted regression tests for transport fallback, streaming cleanup, concurrency, and persistence behavior
5. lightweight backend probe, local-timeout-to-cloud fallback, and cloud-unavailable local requeue regressions
6. Codex-style `/v1/responses` regressions for streamed function-call arguments and multi-turn tool-loop state preservation

Run the local suite with:

```bash
cd /usr/local/bin/router-ollama
.venv/bin/python -m pytest tests/ -v
```

For live router validation, use:

```bash
bash scripts/run_e2e.sh
```

Notes:

- the deterministic workspace run is `178 passed, 29 skipped`
- `tests/test_e2e.py` is environment-dependent and may skip when live backends or localhost HTTP access are unavailable
- a manual deployed-instance smoke has succeeded on the production port for health, non-stream chat, stream chat, and `/v1/responses`
- a targeted live Codex-style multi-turn `/v1/responses` tool-loop check now passes on the current code path
- deeper dashboard hardening and final cutover rehearsal are still tracked in `docs/BUILD_PLAN.md` and `docs/CUTOVER_RUNBOOK.md`
