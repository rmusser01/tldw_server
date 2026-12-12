---
id: TASK-16356
title: Evaluate PostgreSQL AuthNZ session expiry on a UTC clock
status: In Progress
labels:
- backend-audit
- authnz
- postgresql
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While verifying TASK-15721.1091 on dev, PostgreSQL compared UTC-naive session expiry columns with a time-zone-aware current clock. A normal expired fixture remained in the live session set under America/Los_Angeles. The adjacent session-cap cleanup test also failed under the same configured timezone on clean dev. Audit the PostgreSQL AuthNZ session comparisons and writes against their actual database column types. Make the expiry and retention rules of ADR-099 independent of the connection TimeZone, preserving legacy timestamps and SQLite behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run real PostgreSQL coverage with UTC and a non-UTC TimeZone. Explicit refresh expiry and legacy access-expiry fallback agree on which sessions are live, with identical cap and presence results.
- [x] #2 Verify the native cleanup retention boundaries and session lookup or refresh paths that compare the same stored timestamps. Preserve existing live sessions, revocation semantics and SQLite behavior.
- [x] #3 Account for previously stored UTC-naive timestamp inputs and describe any remaining historical timestamp limits in the task.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Related finding TASK-15721.1091. ADR assessment: ADR-099 governs the shared live-session and retention predicates. Enforce the existing timing contract without introducing a new session policy.
Native red runs used connection TimeZone values UTC, America/Los_Angeles, and Asia/Tokyo. Thirteen cases reproduced wrong presence, cap admission, token validation, refresh CAS, cleanup, or offset-aware expiry writes. The admin session count separately reported two active sessions in Los Angeles and zero in Tokyo where the correct count was one.
PostgreSQL expiry readers compare with the UTC database clock. The session repository converts aware expiry inputs to UTC before storing them in the existing TIMESTAMP columns. Naive historical expiry values continue to mean UTC. The admin count uses the same UTC clock for the existing access-expiry criterion.
The production revocation and activity clocks produce local wall time. Cleanup and writers must use the same PostgreSQL TimeZone, since historical rows contain no original zone or offset. The retention fixture now ages the real stored revocation time. It had written a UTC-naive value over the local stamp and failed on unchanged dev.
The exact final 98-case selection passed with zero failures or skips on Python 3.12 and 3.14. That includes 30 native PostgreSQL timezone checks, the real session bootstrap and legacy row backfill, the corrected cap retention fixture, Session Manager and expiry lookups, SQLite session cap and revocation controls, and the admin count. Differential Ruff and Bandit found zero new diagnostics. Changed Python files compile.
Verified on dev and published for review in https://github.com/rmusser01/tldw_server/pull/4569. In Progress pending merge.
PR #4569 previously shared TASK-16174 with #4504. Rebased onto dev. The native PostgreSQL fixture now overrides the production UTC pool setting only for non-UTC cases. All 47 changed tests passed and three schema cases passed on rerun after a 281 microsecond clock mismatch. No new ADR required as the existing UTC storage contract is preserved.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
AuthNZ session expiry compares and writes UTC consistently on PostgreSQL. Presence, cap admission, access and refresh, expiry cleanup, and administration counts agree under UTC, Los Angeles, and Tokyo clocks. The revoke retention fixture ages the local timestamp produced by the repository.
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
