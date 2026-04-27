You are working in `/usr/local/bin/router-ollama`, which is the new refactor target for the Ollama router currently running from `/usr/local/bin/liteLLM/router-ollama.py`.

Read these files first and use them as the source of truth:
- `/usr/local/bin/router-ollama/README.md`
- `/usr/local/bin/router-ollama/docs/MASTER_PLAN.md`
- `/usr/local/bin/router-ollama/docs/ARCHITECTURE.md`
- `/usr/local/bin/router-ollama/docs/CODEX_EXECUTION_PLAN.md`
- `/usr/local/bin/router-ollama/docs/TEST_STRATEGY.md`
- `/usr/local/bin/router-ollama/archive/2026-04-25-router-ollama.py`
- `/usr/local/bin/router-ollama/archive/2026-04-24-router-ollama.py`

Mission:
Refactor the router into a modular, production-ready project rooted at `/usr/local/bin/router-ollama`, while leaving the current production files and directories untouched. All implementation work must happen in the new project directory. The old files are reference-only.

Hard constraints:
- Do not modify anything under `/usr/local/bin/liteLLM` or `/usr/local/bin/liteLLM.260426`.
- Keep the run as autonomous as possible.
- Do not stop at planning when implementation can proceed safely.
- Prefer phased, reversible progress over big-bang rewrites.
- Use comprehensive tests as a gating mechanism for risky work.
- Maintain complete, current documentation as the code evolves.
- Keep a checkpoint file updated throughout the run so work can resume cleanly after interruption.

Autonomy and delegation:
- Use sub-agents whenever doing so would materially increase productivity.
- Before delegating, decide what should stay on the critical path locally and what can run in parallel.
- Delegate bounded, concrete tasks with clear ownership.
- Prefer parallel sub-agents for:
  - codebase inventory
  - test fixture creation
  - focused module extraction
  - documentation updates
  - endpoint contract analysis
- Do not duplicate delegated work locally.
- Integrate and verify sub-agent outputs carefully.

Required checkpointing:
- Create and maintain `/usr/local/bin/router-ollama/docs/CHECKPOINT.md`.
- Update it at the start and end of each substantial work block.
- It must always contain:
  - current phase
  - completed work
  - files changed
  - tests added and tests run
  - known risks/issues
  - exact next steps
  - any in-flight assumptions or open decisions
- Treat this file as the recovery source if the run is interrupted.

Documentation requirements:
- Keep docs current as implementation proceeds.
- Update plan docs when reality diverges from earlier assumptions.
- Add any missing implementation docs needed for maintainability, onboarding, and cutover.
- Document architecture, test strategy, migration status, and operational cutover/rollback steps.

Testing requirements:
- Aim for complete test coverage of critical behavior.
- At minimum, fully cover:
  - `/api/chat`
  - `/api/generate`
  - `/api/tags`
  - `/api/ps`
  - `/api/version`
  - `/v1/models`
  - `/v1/responses`
  - NDJSON streaming behavior
  - SSE streaming behavior
  - tool-call propagation
  - routing decisions
  - context escalation
  - truncation/summarization
  - backend failure and fallback
  - metrics persistence/query behavior
  - dashboard calculation correctness
  - dashboard escaping/XSS prevention
- Add regression tests for known issues called out in the planning docs.
- Prefer tests before or alongside risky refactors, not after.

Priority issues to solve:
- Restore routing correctness by wiring semantic classification into the real request path.
- Prevent request options from unintentionally overwriting model context configuration.
- Fix dashboard metric calculation correctness.
- Eliminate dashboard XSS risk.
- Preserve tool-calling semantics in streaming OpenAI-compatible responses.
- Reduce blocking I/O on async request paths.
- Replace raw mutable globals with explicit state and metrics abstractions designed for reliability and scalability.

Execution rules:
1. Start with Phase 1 from the planning docs: baseline inventory, test harness, and parity coverage.
2. Build a strong baseline before major structural changes.
3. Extract pure logic into `app/` modules incrementally.
4. Keep `app/main.py` and `router_ollama.py` as the future production entrypoint shape.
5. Redesign state and metrics boundaries deliberately, behind interfaces.
6. Keep the repository organized and easy to navigate.
7. Update `/usr/local/bin/router-ollama/docs/CHECKPOINT.md` continuously.

Working style:
- Be proactive and implement, not just analyze.
- Use `rg` for searching.
- Use `apply_patch` for manual edits.
- Keep changes reviewable.
- Run relevant tests frequently.
- If you uncover new risks, document them and keep moving when safe.

Immediate kickoff tasks:
1. Read the planning docs and archived baseline.
2. Create `/usr/local/bin/router-ollama/docs/CHECKPOINT.md`.
3. Write a short current-status summary into the checkpoint.
4. Begin Phase 1 by creating the initial comprehensive test harness and baseline contract/parity tests.
5. Use sub-agents in parallel where that will accelerate inventory, test scaffolding, and documentation.
6. At the end of the session, update the checkpoint with completed work, tests run, remaining gaps, and the next exact steps.
