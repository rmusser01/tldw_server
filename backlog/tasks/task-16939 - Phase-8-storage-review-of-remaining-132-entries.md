---
id: TASK-16939
title: Phase 8 storage review of remaining 132 entries
status: Done
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue TASK-16938 by reviewing account, API key, session, workspace and scheduler authorization, reconciling other entries, repairing confirmed gaps and testing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile all 132 entries with priority caller evidence
- [x] #2 Exercise isolation fixes with regression tests
- [x] #3 Document verification and residual risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: existing ADR-003, ADR-018 and ADR-085 apply. No new durable architecture decision. Plan IMPLEMENTATION_PLAN_phase8_storage.md.
Start at 13c1f579fd2. Confirm owner checks in the five priority areas with negative and positive tests. Reconcile all Phase 7 follow-ups and static entries.
Reconciled 132 names and screened 202 literal inserts. Added owner-scoped scheduler retries and submission checks plus prototype snapshot revalidation. Prototype suite passed 140 tests. Key rotation preserved delegated limits on SQLite and PostgreSQL. Logout and session coverage passed 28 tests.
All five priority areas and VN scene state are covered by regression tests. Real PostgreSQL Scheduler startup stripped the scheme and used a time-dependent partial index. Corrected initialization and repeat setup, then verified all 159 scheduler tests with the optional URL supplied by pg_temp_db. VN passed 137 tests. Active org/team membership tests passed on SQLite and PostgreSQL. Bandit and Ruff showed no new findings relative to 13c1f579fd2 (test assertions excluded from Bandit comparison).
Docs/Operations/Phase_8_access_review.md and phase8_table_review.csv contain evidence and rollout steps. Final runs had no skips. 159 scheduler, 140 prototype, 137 VN, 41 key lifecycle, 36 administration, 28 session, 8 ACP and 2 register checks passed. Full repository suite and deployed data checks were outside this focused run. Existing Bandit and Ruff findings remain.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reconciled 132 names and changed six ownership boundaries in cb34cd57ed9 and daaf956f8ab. Of 97 follow-ups, seven have specific unresolved authority questions and 90 require caller tracing. Verified 551 focused tests on local fixtures. The review register and CI check preserve coverage and limitations.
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
