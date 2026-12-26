---
id: TASK-16561
title: Keep API imports available without fcntl and refuse unsupported recovery
status: Done
labels:
- recovery
- portability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The offline recovery fence currently prevents the llama.cpp API from importing on a POSIX runtime missing fcntl. Require locking before starting recovery, without imposing it on unconfigured workers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The API and runner import without fcntl while unsupported snapshot storage is still refused.
- [x] #2 Without the lock module, recovery rejects controller setup and worker participation before any slot or directory can be created. Existing POSIX recovery tests still pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new ADR. The existing offline recovery locking contract stays in force. Plan 1. Reproduce with the API import test and assert refusal in a clean subprocess. 2. Guard the module import and the locking entry points. 3. Verify API, snapshot and recovery behavior, run static and Bandit checks and open a separate PR.
The existing runner API subprocess regression failed at recovery_fence.py on dev c95f1e5ef01 and in the #5664 integration.
The import now records lock support. Controller initialization checks it before mkdir and all guarded reads and writes refuse entry without it. A fresh interpreter verifies ordinary API imports and unconfigured startup, snapshot refusal, controller and worker refusal and no directory creation. On dev, 411 checks passed. The #5246 and #5664 integration with this change passed 323 tests. No skips. Both the original trial and dev repair log existing Loguru closed capture errors at interpreter shutdown after the tests. Ruff and mypy ratchets passed. Bandit found no new issues. No configuration or documentation change required.
Renumbered to avoid a collision with release #5884. Tracked by https://github.com/rmusser01/tldw_server/pull/5886.
Kept the pre-directory lock availability check independent of #5830's policy initialization. The branch passed 88 runner, recovery and task checks. The clean trial merge with #5830 passed 76 runner and recovery checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the runner and API importable when fcntl is unavailable. Require POSIX file locking before creating or joining an offline recovery directory.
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
