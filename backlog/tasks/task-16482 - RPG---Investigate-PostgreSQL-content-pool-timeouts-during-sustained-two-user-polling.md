---
id: TASK-16482
title: RPG - Investigate PostgreSQL content pool timeouts during sustained two-user
  polling
status: To Do
labels:
- rpg
- postgres
- bug
dependencies:
- TASK-16480
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the local PostgreSQL 18.7 playthrough, repeated RPG and shared view polling eventually returned 500 responses. ChaCha health probes evicted cached owners. Collections also logged PoolTimeout. At the time of inspection the 20 content connections showed idle COMMIT and no database lock wait. Establish which operation holds each checkout and distinguish contention from leaks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reproduce a prolonged two-account run with the default pool and measure checkout and return counts for shared, GM and other active requests.
- [ ] #2 Verify steady-state polling and recovery with bounded checkout usage, no spurious 500 responses and continued membership checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up from TASK-16481. See Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md. ADR required: no for investigation. Consult Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md before any ownership change. The live test used a temporary restart with a larger content pool for diagnosis. Root cause unconfirmed.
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
