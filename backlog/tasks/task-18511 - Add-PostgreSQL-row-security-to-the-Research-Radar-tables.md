---
id: TASK-18511
title: Add PostgreSQL row security to the Research Radar tables
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 22 radar_ tables have an owner_id column but no row security policy. On PostgreSQL only the owner filter in each query keeps accounts apart, so one query without that filter would show another account its rows. Found by rls_coverage_ratchet.py on 2026-12-27 while merging dev into PR 5965. The ratchet is already red on dev for 44 other tables and does not block merges. The minute sweep reads many owners through radar_activity and must keep working, also under a restricted serving role.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every radar_ table has enabled and forced row security with an owner policy
- [ ] #2 A PostgreSQL test shows that a query without an owner filter returns no rows of another account
- [ ] #3 The minute sweep, briefings, imports and account deletion still work under a restricted serving role
- [ ] #4 rls_coverage_ratchet.py no longer lists a radar_ table
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
