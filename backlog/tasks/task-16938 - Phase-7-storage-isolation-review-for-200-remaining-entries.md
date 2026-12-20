---
id: TASK-16938
title: Phase 7 storage isolation review for 200 remaining entries
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow TASK-16937. Trace 73 write candidates with emphasis on MCP management, files, sync and Kanban. Repair confirmed owner isolation gaps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile 200 entries and inspect write candidates
- [ ] #2 Cover and fix confirmed gaps
- [ ] #3 Record verification and remaining risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new decision. Preserve ADR-048 sync expiry and the existing authorization boundaries. Plan IMPLEMENTATION_PLAN_phase7_storage.md.
Inventory from 1474957748c. Check owner predicates, parent lookups, privileged tasks and lifecycle replays against shared fixtures before changes.
Write review covered 73 names and 326 candidate update/delete references. Scoped file metadata and bulk moves by owner. Confirmed Kanban label batches needed board checks and Sync approval retries could undo revocation. Verified 127 MCP API cases, 70 storage and file tests, 74 Kanban and Sync cases and two additional PostgreSQL revocation cases. Existing MCP configuration administration remains intentional. Five broad write families need more caller tests.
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
