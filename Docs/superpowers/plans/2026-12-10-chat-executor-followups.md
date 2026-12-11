# Chat Executor Follow-ups Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. Keep changes reviewable by task and record the test results before closing each item.

**Goal:** Complete TASK-13950.183 through .188 and the related CHAT gate tasks TASK-15643 and TASK-16121 without changing the Chat API or weakening its tests.

**Architecture:** Keep provider dispatch, streaming lifetime, settlement, and authorization in their current owners. Consolidate the audit helper before retargeting the internal patch surface. Treat the independent tool and test changes as separate commits.

**Tech Stack:** Python, asyncio, pytest, Postgres, Ruff, and Bandit.

**Spec:** Acceptance criteria of the existing Backlog tasks and the TASK-13950.25 close-out. Start at dev commit `abf356d739`.

**ADR check:** No new ADR. Preserve [ADR-025](../../ADR/025-llm-provider-adapter-routing-and-overrides.md) gateway ownership, [ADR-067](../../ADR/067-llm-calls-accounted-in-provider-base-class.md) usage accounting, and [ADR-106](../../ADR/106-dev-pr-sanity-only.md) CI tiering. This work fixes or verifies existing behavior; it does not change those rules.

## Stage 1: Provider and Audit Safety

**Status:** Complete

- [x] TASK-13950.188: Verify bounded fallback failure responses in non-stream, direct stream, and a real queued stream. Both direct-stream cases failed before the fix; all six passed after bounding the direct refresh and dispatch HTTP failures.
- [x] TASK-13950.183: Pin mandatory audit failure logging and propagation. The owner case failed before consolidation; both concurrent audit cases now pass with a single helper and a compatibility re-export.
- [x] TASK-13950.185: Delete the unread response-state partial in `completion_pipeline.py`; Ruff F841 is clean. The full gate verification remains in Stage 4.
- [x] Update the reasoning boundary test to match the ADR-138 storage contract. Untouched dev reproduced the stale assertion. The revised test requires signed thinking to be confined to its approved metadata field and verifies visible text, moderation and accounting are unchanged. Ten focused cases passed.

## Stage 2: Determinism and Refactoring Guard

**Status:** Complete

- [x] TASK-13950.186: Emit stable metadata and usage ordering at the source. The 70 metadata/golden cases passed for seeds 1, 2, and 42; 19 settled metadata integration cases passed. Golden fixture unchanged.
- [x] TASK-13950.187: Tighten the V18 opt-out around loop-carried and ambient exception hazards, preserving explicit future inspection. The CodeRabbit follow-ups cover competing import aliases, constructed and qualified logger receivers, and a local Future that shadows an imported alias. All 296 tool tests passed; no Bandit findings.

## Stage 3: Chat Gate Fixtures

**Status:** Complete

- [x] TASK-15643: Confirm the existing owner-fixture correction without changing production isolation. The two cases passed with zero skips on hosted PostgreSQL 18. Removed both exclusions from the workflow and classifier; all 341 CI contract/classifier tests passed.
- [x] TASK-16121: Reproduce the successful holder timing out on a controlled cold usage lookup, then stub the usage writer without touching production accounting. The isolated regression and full hosted checkpoint passed; PR #4480 passed the required dev check rollup.

## Stage 4: Import Ownership and Close-out

**Status:** Complete

- [x] TASK-13950.184: Retarget the moved modules and tests to their dependency owners, keep existing public imports, and remove the obsolete patch surface and Ruff exemption. The new guard rejects both direct and relative facade imports and imports of facade re-exports. Fresh import-order, golden and focused audit tests passed; Ruff and Bandit found no new issues in the touched application code.
- [x] Verify the integrated code on PostgreSQL 18. The [hosted diagnostic](https://github.com/rmusser01/tldw_server/actions/runs/48647618785) passed all 1,509 selected cases with zero skips; only the existing unrelated streaming case remained deselected. The two restored owner-isolation cases also passed in the standalone diagnostic step. Local executor, import-order, Messages, quota, and roleplay checks passed where their fixtures were available. The normal dev PR checks passed on the code commit; the dev policy skips the protected Chat executor job, so the hosted diagnostic ran its pytest and JUnit commands separately.
