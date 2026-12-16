---
id: TASK-16497
title: RPG live WebUI - Join a Game as two players on PostgreSQL
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use two separately authenticated browsers on the live PostgreSQL server to join the same table.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify each player can post and move their own character, see the DM and the other player, and cannot see private DM material.
- [x] #2 Rejoin and confirm both players see the persisted state. Record the browser evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Live validation of the existing WebUI on codex/rpg-webui-modes at af532c6decd. Existing session, roleplay and projection contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md.
Test the integrated WebUI with PostgreSQL and the user-selected llama.cpp endpoint http://0.0.0.0:9931 for Solo. Enter the user-supplied opening through the DM account.
Each player saw one assigned actor. Mira posted and moved A2 to B2 at sequences 8 and 9. Rowan posted and moved E3 to F3 at 10 and 11. All four writes returned 200. Nine player responses excluded the DM note and hidden token. Fresh profiles, reloads, rejoining and an independent PostgreSQL read confirmed the final state. Evidence in Docs/superpowers/evidence/TASK-16495/README.md. The first campaign requests returned 503 during cold initialization. They succeeded once the schema was ready. Only Markdown changed in the repository. Bandit is inapplicable to those files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Join passed for two signed-in player accounts. All three messages appeared once each and both moves persisted without a version conflict.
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
