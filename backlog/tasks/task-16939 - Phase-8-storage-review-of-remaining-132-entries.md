---
id: TASK-16939
title: Phase 8 storage review of remaining 132 entries
status: In Progress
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
- [ ] #3 Document verification and residual risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: existing ADR-003, ADR-018 and ADR-085 apply. No new durable architecture decision. Plan IMPLEMENTATION_PLAN_phase8_storage.md.
Start at 13c1f579fd2. Confirm owner checks in the five priority areas with negative and positive tests. Reconcile all Phase 7 follow-ups and static entries.
Reconciled 132 names and screened 202 literal inserts. Added owner-scoped scheduler retries and submission checks plus prototype snapshot revalidation. Prototype suite passed 140 tests. Key rotation preserved delegated limits on SQLite and PostgreSQL. Logout and session coverage passed 28 tests.
All five priority areas and VN scene state are covered by regression tests. Real PostgreSQL Scheduler startup stripped the scheme and used a time-dependent partial index. Corrected initialization and repeat setup, then verified all 159 scheduler tests with the optional URL supplied by pg_temp_db. VN passed 137 tests. Active org/team membership tests passed on SQLite and PostgreSQL. Bandit and Ruff showed no new findings relative to 13c1f579fd2 (test assertions excluded from Bandit comparison).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
