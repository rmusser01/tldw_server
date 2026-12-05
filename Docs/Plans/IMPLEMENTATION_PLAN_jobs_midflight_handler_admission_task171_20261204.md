# Chatbooks midflight cancellation admission implementation plan

> **For agentic workers:** Execute the root-approved bounded design inline with systematic debugging, test-driven development and verification-before-completion. Root owns review, Git, publication and complete hosted qualification; do not delegate further.

**Goal:** Make the exact midflight export-cancellation test observe actual handler admission before cancellation, preserving every production verdict and the original total time budget.

**Architecture:** Add a test-local `asyncio.Event` set after the fake producer's actual export-file write. After the unchanged 0.15-second setup, establish the original three-second deadline before awaiting that event, then share its remaining time with cancellation/convergence. Keep the real worker, public private-SQLite schema setup/JobManager and existing FakeChatbook boundary; no production or settings-prewarm change.

**Tech Stack:** Existing APPENV Python 3.12.13 plus approved dependency overlay; pytest/asyncio/timeout. Existing static Python 3.11 environment for Ruff, Black and raw Bandit.

**Spec:** Root-approved bounded design in this chat. TASK-13260.278.18.83.171; failed `test_core_worker_cancellation.py::test_core_worker_cleans_export_file_and_stops_renew_after_midflight_cancel`.

## Constraints and causal evidence

- Own only this plan, canonical Task171 and `tldw_Server_API/tests/Jobs/test_core_worker_cancellation.py`; change only the failed test's admission precondition.
- Preserve setup 0.15 s, producer 0.4 s, total verdict window 3.0 s with 0.05 s polling, renewal settle 0.2 s plus observation 1.2 s, teardown 2.0 s and original 300-second/thread pytest cap. No additional admission timeout or additive verdict window.
- Preserve every Jobs/export status, completion, file cleanup and renewal assertion. No skips, xfails, reduced complete-owner coverage, prewarming, production/SQL/quota/policy/CI changes or fake claim/result.
- No server/daemon/app/ResourceManager/model/SDK startup, broad conftest/session/cache/signal hooks, installs, shared model-cache reads, Git/index/ref/network/log/artifact access or extra agents. Local permission covers only the exact existing owned unit-worker coroutine with its stop event, after source/profile preflight.
- Original repaired-head PR4264: run 47371683802, head `8d514d31507b574dd660caec65c5a59bac4dc219`, pull_request attempt 1, jobs-suite.yml, SQLite job 145184385809 / runner 1000988101. Actual tests failed 16:22:26–16:39:22; 1 failed / 2576 passed / 4 skipped / 1580 deselected / 989.33 s. Root holds the sole consumed log: 1456313 bytes / 7307 lines / SHA256 `255f0e19204eb9ba0a5a1ab6befb90b4d4d9dc07c865a4e332eabf3e11d5e139`.
- Retained bounded rows: first acquire 16:24:06.416; gate false, queue unpaused/undrained, quota zero by .418; cold config .419–.784; cancellation .797; later acquire retries and stop. No actual acquired/handler row or worker exception observed. The Jobs row is cancelled but export status remains PENDING.
- Source ordering: worker `_acquire_chatbooks_job` delegates real acquisition to a thread before updating export status; `JobManager.cancel_job` terminally cancels queued rows; SQLite acquire selects only queued rows; only an admitted worker writes export IN_PROGRESS before invoking the producer. This supports a missing pre-admission test precondition, not a demonstrated midflight product fault or flakiness claim. Historical other-head Jobs passes are not promoted to this failure/head.
- ADR required: no. Test synchronization changes no durable ownership/admission rule. Existing ADR-058/080 govern production identity/operation ownership; ADR-059 governs canonical tracking.

## Stage 1: Bind genuine pre-change RED and preflight local boundaries

**Goal:** Bind the actual hosted failure to the missing admission precondition before source correction, and determine whether local execution is safe.
**Success Criteria:** Genuine original hosted RED and source/log ordering are retained. Local import refusal remains fail-closed; environment errors are never counted as controlled RED or product failures.
**Tests:** Baseline syntax/Ruff/Black/raw Bandit and hashes; attempted exact-node preflights only, with original public SQLite/worker boundaries preserved. No worker or SDK executes locally.
**Status:** Complete

- [x] Complete source-only import/startup preflight and submit exact private fixture/profile/control for root disposition before runtime; root approved the four unchanged house fixtures/control/refusal guard. The guarded module import then identified a prohibited SDK boundary; dependent runtime is held.
- [x] Reuse only approved unchanged fixture ASTs from Jobs `_bootstrap_jobs_routes_env`, `_jobs_minimal_env`, `_reset_jobs_acquire_gate` and root `_reset_blocked_owner_cache`; no DB provisioning replacement or global cleanup hooks.
- [x] Preserve the proposed delayed-real-acquire control privately, but do not run it past the SDK refusal. It never reaches a worker; no valid controlled RED or GREEN is claimed.
- [x] Root explicitly approves the genuine retained hosted failure as pre-change RED after preflight refusal: the old test fails export PENDING versus CANCELLED, with cold first-acquire work crossing its unconditional cancellation and no handler/claim observed. No product fault or flakiness claim follows.

## Stage 2: Add actual producer-entry synchronization

**Goal:** Cancel only after handler admission without extending the existing verdict window.
**Success Criteria:** Only the agreed producer-entry Event and shared remaining deadline change; all original assertions/other functions/budgets remain exact. Behavior GREEN is reserved for complete standard new-head hosted Jobs suites.
**Tests:** Static AST and byte-inverse checks; no further local worker/module/environment execution after the SDK refusal.
**Status:** Complete

- [x] Add `export_started = asyncio.Event()` beside the private export path; inside the existing fake producer, set it immediately after `export_path.write_text(...)`, before the unchanged 0.4-second sleep.
- [x] Keep the 0.15-second setup. Move the existing deadline before the new event wait, then cancel through the real manager:

```python
await asyncio.sleep(0.15)
deadline = time.time() + 3.0
await asyncio.wait_for(export_started.wait(), timeout=max(0.0, deadline - time.time()))
jm.cancel_job(int(job["id"]))
```

The original convergence loop follows immediately, with its original body and every assertion unchanged.

- [x] The event wait consumes the original three-second window; it does not get an independent timeout. An unadmitted worker fails the precondition honestly.
- [x] Defer all behavior GREEN to standard complete Jobs SQLite/PostgreSQL suites on the reviewed new head, per root's explicit post-refusal disposition. Do not bypass the SDK guard, fabricate a worker namespace or reconstruct an environment.

## Stage 3: Scoped verification and freeze

**Goal:** Provide reviewable source and honest local evidence without broader runtime.
**Success Criteria:** Actual hosted RED, static/inverse results and source bytes are bound; original assertions/timing constants and other test functions are preserved; no local GREEN or controlled RED is invented.
**Tests:** Static syntax/Ruff/Black/Bandit, AST/inverse checks, canonical task/whitespace checks only. No further local runtime/environment attempts.
**Status:** Complete

- [x] Verify all original assertion ASTs and sleep-call ASTs in the target, and every other function/decorator, remain unchanged. A byte-exact inverse restores the complete baseline, proving only the agreed additions/deadline move.
- [x] Record raw baseline/current tool results with no suppression or false clean claim; freeze source/plan/task and private evidence hashes.
- [x] Stop before Git/index/ref or publication. Keep task In Progress while complete hosted acceptance is open.

## Stage 4: Complete-owner hosted acceptance (root-owned)

**Goal:** Qualify complete Jobs SQLite and PostgreSQL owners on the final reviewed published head.
**Success Criteria:** Both standard complete owners pass without reducing coverage, policy, assertions or budgets; fresh actual native/hosted evidence is recorded.
**Tests:** Original jobs-suite.yml SQLite/PostgreSQL jobs and any original required/admitted owners.
**Status:** Not Started

- [ ] Root independently reviews actual/index candidate, publishes normally and records complete current-head hosted results.

## Verification record

Canonical duplicate/id lookups returned no matches; Task171 exists before repository edits. No other test body changed and no Jobs unit worker has been started locally for this task. Private evidence root: `/private/tmp/task171-chatbooks.oqkuQl`.

Baseline test module SHA256 `9919d88810fd1707bfa5e6c15a06d851dc157638cb71a9698a4f3e0ef7c7abac`, 17298 bytes, five test functions. Syntax/Ruff/Black pass; raw Bandit exits 1 with eighteen existing LOW B101 assertion findings and zero errors.

The exact private profile uses existing-empty-exclusive `runtime-env`, the original 300-second/thread cap, explicit asyncio/timeout plugins, `--noconftest`, only the four approved unchanged house-fixture ASTs, private SQLite/env/log/cache paths, Docker/offline switches, OTEL disabled and Jobs audit/background features off. The optional-import boundary raises a `BaseException` subclass before app.main/model SDK execution, so it cannot be caught as an optional-dependency fallback or turn into fake success. The test-module-only asyncio proxy and real-acquire/cancel delegates do not alter the worker's asyncio or manufacture claims/results.

Two setup preflights are preserved separately from meaningful RED:

1. `delayed-acquire-red`: exit 1, one setup error, 1.06 s. The worker import reaches Personalization through ChatbookService/Notes/Sync and cannot find `tldw_profile_core`. Source-only inspection finds the existing package at `packages/tldw_profile_core/src`, importing only schema/model code, stdlib, Pydantic and rfc8785. Only that repository source directory is added to private PYTHONPATH; no installation, SDK startup or settings prewarm.
2. `delayed-acquire-red2`: exit 1, one setup error, 1.11 s. The refusal guard stops `core_jobs_worker` import → `chatbook_service.py:211` → `Embeddings/ChromaDB_Library.py:20` → `import chromadb`, before SDK module execution. No unit-worker coroutine or test producer starts. The guard remains enabled and uncaught; no optional fallback, fake module or new service/resource-manager is introduced.

Both are environment/import preflight errors, not RED tests, native proof or product failure diagnoses. Root was notified immediately on the SDK refusal. No broad Jobs/module run, Git/index/ref/network/log/artifact action or additional local startup investigation is performed.

Root then explicitly approved the retained actual hosted failure as genuine pre-change RED and authorized only the minimal source correction, static/inverse checks and independent review. No further local environment/runtime attempts are permitted or made; standard new-head complete Jobs SQLite and PostgreSQL suites will provide behavior GREEN after normal publication. The private delayed-acquire harness stays unused beyond its two setup errors; no large AST fake-worker or reconstructed environment is built.

Final source candidate SHA256 `b480aeaf8320409b4ea54f613df3ebc66baa9c277ff5d55c7e8d22b26d901f96`, 17464 bytes. Only `test_core_worker_cleans_export_file_and_stops_renew_after_midflight_cancel` changes. All original assertion and sleep-call ASTs are identical; the other four test bodies/decorators remain identical. Removing the Event definition/set and reversing only the deadline/wait/cancel edit restores every baseline byte and SHA256 `9919d88810fd1707bfa5e6c15a06d851dc157638cb71a9698a4f3e0ef7c7abac`.

Fresh syntax, Ruff and Black checks pass. Raw baseline/current Bandit each exit 1 with eighteen existing LOW B101 assertion findings and zero errors, with no suppression or new finding class/count. The untracked private profile separately has one MEDIUM B102 for root-approved unchanged house-fixture AST execution, zero errors; that is disclosed rather than treated as a clean report. No local GREEN, actual pre-cancel processing observation, complete Jobs pass, product fix or native acceptance is claimed. Root's actual/index review and complete new-head hosted suites remain required.
