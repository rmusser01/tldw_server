---
id: TASK-16481
title: RPG - Replay the two-account session with a live AI GM on PostgreSQL
status: In Progress
labels:
- rpg
- ai
- uat
dependencies:
- TASK-16480
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replay a tabletop encounter using model-generated narration, two independently authenticated users and the PostgreSQL environment. Verify the rapid message and movement flow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Use a live model through the linked RPG workflow and verify its response and what the player sees.
- [ ] #2 Exercise movement immediately after a post, reconnect, encounter play and revocation. Document results and any gaps.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md.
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
