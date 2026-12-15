---
id: TASK-16121
title: Isolate chat saturation testing from cold usage database setup
status: Done
labels:
- ci
- testing
- chat
references:
- https://github.com/rmusser01/tldw_server/pull/3612
- https://github.com/rmusser01/tldw_server/actions/runs/45662221863/job/139431175721
- tldw_Server_API/tests/Chat/unit/test_chat_service_fallback.py
- TASK-13950.25
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Chat executors gate on PR #3612 timed out while releasing the successful caller in the non-stream saturation regression. Isolate the capacity test from cold usage database initialization.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve the capacity rejection and no-dispatch assertions and verify holder completion on a cold or simulated slow database path.
- [x] #2 Verify the focused Chat executor tests and the new PR check.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This change isolates a test dependency and preserves the chat execution and usage accounting contracts.
The hosted traceback reached the original saturation assertions and timed out while the successful holder waited for SQLite usage-schema initialization. A controlled stall in the same dependency reproduced the timeout before the fix. The existing usage-log test mock keeps the capacity, rejection, release and no-dispatch assertions unchanged. The controlled case passed after the fix. The entire fallback file passed 378 tests independently. The broader Chat unit selection passed 830 tests with 6 local PostgreSQL variants skipped. Ruff, whitespace and the Bandit baseline comparison passed with no new findings.
Renumbered on PR #3612 after the Quick Ingest task reached dev with the same number.
Plan: Docs/superpowers/plans/2026-12-10-chat-executor-followups.md. ADR required: no; isolate the test without changing provider accounting. PR #3612 merged but its executor job was skipped and dev still used the real usage lookup in this test. A controlled cold pool lookup timed out before the fix. The successful caller finishes with the audit dependency isolated, preserving real capacity and no-dispatch assertions. Leave hosted verification open.
The simulated cold lookup regression passed and the exact chat-executors selection passed on PostgreSQL 18: 1507 passed, zero skips (https://github.com/rmusser01/tldw_server/actions/runs/48643577181). PR #4480 at 445a164417 passed the dev required-check rollup; the Chat executor job is skipped by dev policy (ADR-106), so the separate hosted diagnostic verified that selection. Bandit found no new issues. No production behavior or docs changes were needed for the fixture change. PR: https://github.com/rmusser01/tldw_server/pull/4480.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Isolated cold usage lookup in the saturation test while preserving the real holder, capacity rejection and no-dispatch assertions. Verified the focused tests and the hosted executor selection.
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
