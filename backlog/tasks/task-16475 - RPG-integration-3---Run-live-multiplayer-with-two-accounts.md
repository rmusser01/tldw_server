---
id: TASK-16475
title: RPG integration 3 - Run live multiplayer with two accounts
status: In Progress
labels:
- rpg
- uat
dependencies:
- TASK-16474
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the integrated RPG with a GM and player against an isolated live server with real account authentication.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Create separate test accounts and play through a shared session including messages, encounter turns and movement.
- [ ] #2 Verify shared state, private GM data, persistence and revocation and record the results.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify the existing RPG shared view decision with live test accounts and record any gaps.
Live profile on loopback using the integrated FastAPI and Next.js sources and isolated development SQLite storage. Use two disposable non-admin accounts, explicit RPG permissions and a GM-only campaign management grant.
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
