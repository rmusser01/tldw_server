---
id: TASK-16515
title: RPG 11 P2 - Multiplayer
status: Done
labels:
- rpg
- P2
dependencies:
- TASK-16525
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Share campaigns with distinct player and GM permissions while keeping GM information private.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Invite and revoke users with explicit role and character rights.
- [x] #2 Enforce visibility on state, context, event history, rules, proposals, summaries and tools.
- [x] #3 Exercise concurrent turns, private GM information and access revocation with multiple users.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 11 of 12. Dependencies track the requested delivery order.
ADR assessment: New ADR required. Docs/ADR/347-rpg-explicit-party-projection.md will document GM-owned storage, session grants, explicit shared state and player permissions. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required and proposed in Docs/ADR/347-rpg-explicit-party-projection.md. Verification: Three domain tests including a two-connection race, a three-principal authenticated route test with isolated stores and mocked account lookup, and 89 UI tests passed. Strict diagnostics clean across 23 files. Bandit, Ruff and lint clean. No real invitations sent.
Follow-up with TASK-16522. Active GM sessions refresh automatically. Guests see public actors and speakers by name. A denied write rechecks access while allowing read-only accounts to stay at the table. Verified with the six party and tabletop tests plus the shared view and workspace component suites.
RPG work previously recorded as TASK-16471 was renumbered during PR 5832 integration to preserve the separate dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Session owners grant accounts character rights or spectator access. Guests see an allowlisted table view. Revocations and player actions are serialized in the owner store.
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
