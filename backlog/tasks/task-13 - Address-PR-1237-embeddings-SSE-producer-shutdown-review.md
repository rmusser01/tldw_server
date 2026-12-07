---
id: TASK-13
title: Address PR 1237 embeddings SSE producer shutdown review
status: In Progress
assignee: []
created_date: 2026-05-03 20:16
updated_date: 2026-05-03 20:19
labels:
- pr-review
- openapi
- embeddings
- phase4
dependencies: []
references:
- https://github.com/rmusser01/tldw_server/pull/1237
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the non-inline CodeRabbit PR #1237 review-body finding that the unified embeddings orchestrator SSE normal shutdown path can await an infinite producer without cancelling it. Keep the change narrow to producer cancellation/lifecycle semantics and focused tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unified embeddings orchestrator SSE normal generator close cancels the producer before awaiting it.
- [x] #2 A focused regression fails before the fix and passes after it.
- [x] #3 Focused tests, Bandit touched-source scope, and git diff --check are run and recorded.
- [x] #4 Explicitly closing the unified body iterator after a delivered frame and disconnecting an active consumer both stop and await the producer before releasing that request’s Redis client. Normal exhaustion and task cancellation remain covered.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a focused regression around STREAMS_UNIFIED orchestrator_events body iterator close that proves generator shutdown returns promptly and cancels the producer. 2. Patch only the normal shutdown path to cancel the producer before gather, matching the existing cancellation path. 3. Run focused embeddings SSE tests, Bandit on touched source/tests, and git diff --check. 4. Record verification and push the PR review-fix commit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RED: test_embeddings_orchestrator_events_unified_normal_close_cancels_producer timed out before the fix while awaiting the still-running producer task. GREEN: focused normal_close regression passed after the production change. Adjacent verification: test_orchestrator_sse_unified_flag.py plus test_orchestrator_sse.py passed with existing Redis-fixture skips (1 passed, 5 skipped); OpenAPI embeddings orchestrator contract selection passed (1 passed). Bandit source scope reported 0 findings in /tmp/bandit_pr1237_embeddings_sse_producer.json. git diff --check passed.
Follow up PR #1237 with the dev-reproduced direct generator-close case found while validating Research PR #3886. End and observe the unified embeddings SSE producer before releasing its Redis client on explicit close, disconnect, cancellation and normal completion. The earlier finite-stream control remains valid. A separate native async generator control demonstrated one live producer after aclose() on both dev and the Research implementation.
Follow-up to [PR #1237](https://github.com/rmusser01/tldw_server/pull/1237) found during [Research #3886](https://github.com/rmusser01/tldw_server/pull/3886), implemented in [PR #3891](https://github.com/rmusser01/tldw_server/pull/3891). The historical finite-stream fix and regression remain valid. The dev probe still observed one pending producer after direct close of an active stream; the final probe observed zero. Across the full lifecycle lane, dev reproduced 12 failures and five historical/compatibility controls passed. Every one of the 17 cases passed at `07749eba825cc28abd3a9ff58e292bb404d4e5c3`.

The unified body cancels and awaits its producer before closing the request’s Redis client. Explicit close, finite iteration, consumer cancellation and ASGI shutdown share cleanup. Independent producer cancellation or terminal failure wakes its waiting consumer. The Redis connection is still established before headers, and its cleanup is idempotent when the connection is admitted but the body never starts. An injected transient snapshot failure produced the existing error frame without exposing the fixture's private exception detail. Legacy stream frames and permissions were checked.

The additional ASGI 2.4 control timed out with a blocked first snapshot, a delivered disconnect and no heartbeat or timeout on the initial implementation. Its ASGI 2.3 counterpart passed. The final transport listens for peer disconnect on 2.4+ while preserving Starlette’s send-side ClientDisconnect behavior, and joins the listener on normal completion. The embeddings and [MediaWiki #3890](https://github.com/rmusser01/tldw_server/pull/3890) responses share the exact same transport helper (Git blob `66d1f02a81ed673bd57853f21a1c580965d8ff0e`) and release their own resources.

The 239-test final Redis 8.4.0 run passed with zero failures, errors or skips. It covers the public embeddings SSE and snapshot paths, the original finite regression, orchestrator parity, streaming utilities, permissions, service OpenAPI and endpoint structure pins. A separate real HTTP client read its summary from a private Uvicorn/Redis pair, disconnected and observed the producer stopped before the actual Redis close. Denied credentials/permissions produced 401/403 without acquiring Redis. The OpenAPI operation matched dev byte for byte. All 48 combined lifecycle, streaming and Research heartbeat cases passed at #3886 head `b852072c74`. Both whole-tree merge directions matched with #3886 and #3890 at `10d2ad6e3b`.

The default parallel local CI fast tier passed all 16 new cases, the normal hooks passed, both documentation copies matched, and all 15 backlog format/ID tests passed. All four touched Python files compiled and passed Ruff. Production Bandit reported zero findings. Test Bandit reported zero after excluding pytest assertion rule B101, the only raw test result. ADR required: no. [ADR-022](https://github.com/rmusser01/tldw_server/blob/8c0c7b72a43ffd0d73965238086e6e4261a732fa/Docs/ADR/022-embeddings-api-and-media-pipeline.md) governs embeddings endpoint reliability and Redis ownership. This fixes the existing response lifecycle and the shared helper implements ASGI transport semantics. Teardown waits for cooperative cancellation before releasing the connection, so a snapshot implementation that blocks cancellation can delay completion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Addressed the PR #1237 non-inline embeddings SSE review finding by cancelling the long-running unified orchestrator producer before awaiting it on normal stream completion. Added a focused regression proving the body iterator completes promptly and the producer task is cancelled.

The [original PR #1237](https://github.com/rmusser01/tldw_server/pull/1237) finite-stream correction remains in place. [Follow-up PR #3891](https://github.com/rmusser01/tldw_server/pull/3891) closes an active or unopened unified monitor, observes its producer before releasing Redis, and handles ASGI 2.4 receive-only disconnects during stalled reads and sends. The historical regression, the native Redis suite and real HTTP disconnect all pass. This task remains In Progress for review.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
