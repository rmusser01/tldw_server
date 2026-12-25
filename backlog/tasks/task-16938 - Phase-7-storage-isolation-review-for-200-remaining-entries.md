---
id: TASK-16938
title: Phase 7 storage isolation review for 200 remaining entries
status: Done
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow TASK-17967. Trace 73 write candidates with emphasis on MCP management, files, sync and Kanban. Repair confirmed owner isolation gaps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile 200 entries and inspect write candidates
- [x] #2 Cover and fix confirmed gaps
- [x] #3 Record verification and remaining risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new decision. Preserve ADR-048 sync expiry and the existing authorization boundaries. Plan IMPLEMENTATION_PLAN_phase7_storage.md.
Inventory from 1474957748c. Check owner predicates, parent lookups, privileged tasks and lifecycle replays against shared fixtures before changes.
Write review covered 73 names and 326 candidate update/delete references. Scoped file metadata and bulk moves by owner. Confirmed Kanban label batches needed board checks and Sync approval retries could undo revocation. Verified 127 MCP API cases, 70 storage and file tests, 74 Kanban and Sync cases and two additional PostgreSQL revocation cases. Existing MCP configuration administration remains intentional. Five broad write families need more caller tests.
Code commits a79babf0c2b and 0dcd9989ac8. Verified 293 distinct focused tests including 18 A/B tests and two register tests. PostgreSQL and SQLite covered both file writes and device revocation. Bandit non-assert baseline 2 unchanged. Ruff 11 to 9 with no new findings. No full suite or deployment. See Docs/Operations/Phase_7_access_review.md and Docs/Operations/phase7_table_review.csv. ADR-048 and ADR-120 remain applicable. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reconciled 200 names. Reviewed the 73 write candidates, including MCP administration, and fixed owner or lifecycle enforcement for five names. A/B jobs now rely on the queue owner. Five write families and 127 static entries need further verification.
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
