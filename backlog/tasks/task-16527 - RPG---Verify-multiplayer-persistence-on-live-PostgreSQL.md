---
id: TASK-16527
title: RPG - Verify multiplayer persistence on live PostgreSQL
status: Done
labels:
- rpg
- postgres
- uat
dependencies:
- TASK-16526
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the actual RPG store with a disposable PostgreSQL profile and independently authenticated participants. Address compatibility problems required to complete the playthrough.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the real PostgreSQL backend handles campaign, session, party and event persistence.
- [x] #2 Confirm storage isolation, continuity and permissions with two accounts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify existing PostgreSQL storage and checkout ownership under Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md.
PostgreSQL 18.7 with a restricted application role handled the RPG store, including an actual linked chat. Reopened game after server restart at event 18 with Sable at D2. Added a pg_restricted_backend regression for receipts, access, stale movement, proposals and continuation. All 275 RPG tests, Ruff and production Bandit passed. TASK-16482 tracks a sustained polling timeout. Technical details in the linked plan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced SQLite-only RPG schema and key assumptions with backend-specific initialization, returned IDs and named fields. Verified persistence and scoped access on PostgreSQL.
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
