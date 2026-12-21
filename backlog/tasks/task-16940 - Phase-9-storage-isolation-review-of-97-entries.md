---
id: TASK-16940
title: Phase 9 storage isolation review of 97 entries
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue TASK-16939. Trace federation, grants, overrides, Prompt Studio and VN saved state, fix confirmed gaps and reconcile the remaining names.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account for all 97 Phase 8 follow-ups
- [ ] #2 Test and repair confirmed isolation gaps
- [ ] #3 Document verification, intentional access and remaining work
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment retains ADR-017, ADR-018, ADR-055 and ADR-085. Existing ownership and membership rules apply. No new ADR. Plan IMPLEMENTATION_PLAN_phase9_storage.md.
Traced current writer functions for 97 entries. VN Play tests passed (147). Added negative coverage for identity ownership and verification, competing grant inserts, admin hierarchy, legacy project permissions and meeting session ownership.
Register Docs/Operations/phase9_table_review.csv reconciles 97 entries and 130 writer references. Changed 14, scoped 25, internal 3, follow-up 55. Added protections to meeting event and dispatch writes, watchlist group parents, VN branch and event reads and writes. Database and admin regression runs include PostgreSQL via repository Docker fixtures.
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
