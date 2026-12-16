---
id: TASK-16480
title: RPG - Verify multiplayer persistence on live PostgreSQL
status: In Progress
labels:
- rpg
- postgres
- uat
dependencies:
- TASK-16479
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the actual RPG store with a disposable PostgreSQL profile and independently authenticated participants. Address compatibility problems required to complete the playthrough.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Verify the real PostgreSQL backend handles campaign, session, party and event persistence.
- [ ] #2 Confirm storage isolation, continuity and permissions with two accounts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify existing PostgreSQL storage and checkout ownership under Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md.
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
