# Moderation Worker Policy Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** TASK-13950.205: enforce stable persisted edits on the first eligible worker call due after five seconds without restarting workers.

**Architecture:** Build one replacement snapshot away from live API state. A registration-owned synchronous coordinator serializes refresh and publishes by reference; async hooks offload resolution, then use existing moderation execution.

**Tech Stack:** Python stdlib, existing PolicyCompiler, gateway hooks, ModerationReviewStore, pytest.

---

[Design](../specs/2026-12-13-moderation-worker-reload-design.md).
ADR required: no. Preserve [ADR-025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md)
and [ADR-097](../../ADR/097-moderation-killable-stdlib-regex-execution.md).
No new DB schema, public API, poller, queue or regex engine.

Run from the repo root with the project virtualenv activated. In this worktree
use the shared project environment if there is no local one. Confirm imports
resolve to this checkout. Use these shell variables throughout:

```bash
source /Users/appledev/Documents/GitHub/tldw_server/.venv/bin/activate
export PYTHONPATH=".:tools/backlog-py/src:${PYTHONPATH:-}"
M=tldw_Server_API/app/core/Moderation
T=tldw_Server_API/tests/Moderation
S=tldw_Server_API/app/services
W=$T/test_worker_policy_reload.py
I=$T/test_worker_policy_incidents.py
python -m backlog_py --cwd . task TASK-13950.205
rg -n 'register_moderation_gateway_hooks\(' tldw_Server_API/app
```

For every stage, run the named test first and record the expected behavioral
failure (not an unrelated dependency or collection error). Repeat after the
change. Keep the task current via backlog-py. Before each commit, run Stage 5's
changed-file checks on that stage, inspect the staged diff and include the task.

## Stage 1: Build the candidate

**Status:** Complete. **Success:** No partial or tolerant worker loads.

- [x] In `$W` test real writers, historical values, initial absence, invalid
  startup followed by deletion, and restoration. Probe all three files before
  parsing. Remember observed kinds even when a candidate fails.
- [x] Share transformations with moderation_service.py. Use
  ModerationService.for_worker() for strict configuration and limits only.
  WorkerLoader.load(previous, force=False) in worker_policy.py returns a
  Snapshot with its evaluator, not a second service or the API singleton.
- [x] Exercise invalid recognized JSON values, empty files, runtime reset,
  permission failures, unstable reads and same-mtime replacement. Restat after
  compilation. Compare rejected lines as a multiset against the last published
  allowance; test duplicates, removal and reintroduction.

## Stage 2: Serialize refresh and recovery

**Status:** Complete. **Success:** One due load across threads and event loops.

- [x] In worker_refresh.py inject a loader and monotonic clock into WorkerPolicy.
  Share a future between current() and async_current(). Keep I/O outside the
  state lock and let a sync caller claim queued work. Publish the result and
  completion-based deadline together. Force a fresh read after failure.
- [x] In test_worker_refresh.py use events and a fake clock to verify contention,
  executor progress, cancellation, submission failure, retained policy,
  unavailable startup, and recovery. Notify outside the lock in publication order.

## Stage 3: Report operational failures

**Status:** Complete. **Success:** Review items are readable and sanitized.

- [x] Test an empty review database and storage outages in `$I`. In
  worker_incidents.py prepare the schema before traffic, retry after failure,
  and keep reload reports separate from regex execution metrics.
- [x] Verify fixed metadata, per-episode suppression, one-minute retry,
  cross-worker bucket deduplication, stale completions and recovery. Reporting
  failures cannot change enforcement.

## Stage 4: Connect the gateway

**Status:** Complete. **Success:** Worker calls keep one policy through output.

- [x] Bind a cache per hook pair in gateway_hooks.py. Replace both hooks on
  API promotion in LLM_Calls/gateway.py. Preserve captured hooks, including
  split pre/post dispatch, and make stale removers harmless.
- [x] Use async_current() for async calls. Test cancellation before post-only
  stream ownership, close failures and early refusal termination. Close unread
  async sources before yielding a refusal. Test reuse of the snapshot evaluator
  and the real persisted blocklist with a stub provider in test_worker_gateway.py.
- [x] Opt in only standalone bootstrap registrations. Inspect each call
  below, not embedded worker loops. Include a registration inventory test.

```text
tldw_Server_API/app/services/{media_ingest_jobs_worker,audio_jobs_worker}.py
tldw_Server_API/app/core/{Embeddings/services,Research,Explainer,Data_Tables}/jobs_worker.py
tldw_Server_API/app/core/TTS/tts_jobs_worker.py
tldw_Server_API/app/core/Collections/reading_import_jobs_worker.py
tldw_Server_API/app/core/Prompt_Management/prompt_studio/services/jobs_worker.py
tldw_Server_API/app/core/Evaluations/embeddings_abtest_jobs_worker.py
```

- [x] Test both registration orders, repeated calls/removal, stale refresh
  after promotion, API-only edits, disabled-to-enabled overrides, both JSON
  sources, exemptions, post-only calls, cold refusal and recovery, and a
  stream spanning a policy change. Run `python -m pytest -q "$T"/test_worker*.py "$T"/test_gateway_hooks*.py`.

## Stage 5: Verify and document

**Status:** Complete. **Success:** Both acceptance criteria proven, no
new findings, documentation and task evidence current.

- [x] Update `Docs/Code_Documentation/Moderation-Guardrails.md` worker paragraph:
  five seconds after completion, next eligible call, shared paths and review
  DB, atomic replacement, deletion versus intentional clear, degraded and
  cold-start behavior, recovery, and manual restart for config-path changes.
- [x] Run all Moderation tests plus the Workflow regression. Expect no new
  failures. Compare unexpected failures with the clean dev base.
- [x] For each stage scope checks to its explicit staged paths. Use the
  following from the root (Bash); expect no compiler errors, new lint or
  security findings. Inspect Bandit results including expected test asserts.

```bash
python -m pytest -q "$T" tldw_Server_API/tests/Workflows/test_engine_llm_user.py
git diff --cached --check
git diff --cached --name-only -z | xargs -0 pre-commit run --files
if ! git diff --cached --quiet -- '*.py'; then
    git diff --cached --name-only -z -- '*.py' | xargs -0 python -m py_compile
    git diff --cached --name-only -z -- '*.py' | xargs -0 ruff check --no-cache
    git diff --cached --name-only -z -- '*.py' | xargs -0 python -m bandit -f json -o /tmp/task-13950.205-bandit.json
fi
```

- [x] Request independent review of the integrated diff. Record commands,
  results, skips, ADR assessment and review fixes in TASK-13950.205.
  Do not mark merged or arm auto-merge during implementation.

Verification: 767 passed across Moderation, Workflow engine user context,
gateway policy hooks and worker registration inventory. The separate startup
selection including Embeddings passed 24 tests (overlapping gateway coverage).
No new Ruff diagnostics or Bandit findings outside pytest assertions.
