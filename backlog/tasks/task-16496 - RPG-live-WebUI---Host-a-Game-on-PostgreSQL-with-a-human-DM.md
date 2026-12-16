---
id: TASK-16496
title: RPG live WebUI - Host a Game on PostgreSQL with a human DM
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Run the integrated Host a Game view with a DM account, two distinct player accounts and explicit human direction for the DM.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Grant separate character rights, keep private notes separate and publish human-directed narration.
- [x] #2 Check both player messages, the visible map and persistent DM state on PostgreSQL. Document any limit on human participation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Live validation of the existing WebUI on codex/rpg-webui-modes at af532c6decd. Existing session, roleplay and projection contracts in Docs/ADR/336-rpg-session-continuation.md, Docs/ADR/337-rpg-roleplay-link.md and Docs/ADR/338-rpg-explicit-party-projection.md.
Test the integrated WebUI with PostgreSQL and the user-selected llama.cpp endpoint http://0.0.0.0:9931 for Solo. Enter the user-supplied opening through the DM account.
The DM account assigned Mira and Rowan separately in Manage party, saved a private note and published the user-supplied opening verbatim. All three public messages and the private state survived reload. A second process verified 11 events against the PostgreSQL backend. Evidence in Docs/superpowers/evidence/TASK-16495/README.md. The first campaign requests returned 503 during cold initialization. They succeeded once the schema was ready. Only Markdown changed in the repository. Bandit is inapplicable to those files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Host passed with a human-authored opening. Automation operated all three accounts. Both players responded and moved while the note and hidden Keeper remained private.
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
