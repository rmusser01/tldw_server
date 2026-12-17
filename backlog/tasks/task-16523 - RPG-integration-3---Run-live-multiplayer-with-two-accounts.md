---
id: TASK-16523
title: RPG integration 3 - Run live multiplayer with two accounts
status: Done
labels:
- rpg
- uat
dependencies:
- TASK-16516
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the integrated RPG with a GM and player against an isolated live server with real account authentication.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Create separate test accounts and play through a shared session including messages, encounter turns and movement.
- [x] #2 Verify shared state, private GM data, persistence and revocation and record the results.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify the existing RPG shared view decision with live test accounts and record any gaps.
Live profile on loopback using the integrated FastAPI and Next.js sources and isolated development SQLite storage. Use two disposable non-admin accounts, explicit RPG permissions and a GM-only campaign management grant.
Played The Lantern Coast on SQLite with two independently authenticated Chrome sessions and API clients. Tested invitations, spectator restrictions, player control, hidden GM material, two rounds, a check, resource use, messages, movement, rejoining, continuation and revocation. A rapid post then move returned 409. The refreshed board accepted a retry once. Final state had 21 events. No external model or PostgreSQL was used. Evidence is in the plan and the local ignored output/playwright/rpg-16475 folder. No new application code. Integrated RPG Bandit scan clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The GM and player saw consistent public state. Sable reached D2 and persisted after reconnect. The next session inherited character and map state with fresh permissions. Revocation removed the player view and denied reads, writes and retries.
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
