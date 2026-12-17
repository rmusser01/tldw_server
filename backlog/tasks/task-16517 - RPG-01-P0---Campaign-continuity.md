---
id: TASK-16517
title: RPG 01 P0 - Campaign continuity
status: Done
labels:
- rpg
- P0
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue an existing campaign from a selected session without losing party or world state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An owner can start from a committed session in the same campaign or start fresh.
- [x] #2 Characters, inventory, quests, NPCs, locations, factions and clocks persist independently, excluding pending changes and session notes.
- [x] #3 Replay, retries, stale or incompatible requests and owner isolation are tested.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 1 of 12. Dependencies track the requested delivery order.
ADR required: yes. Docs/ADR/345-rpg-session-continuation.md proposes an immutable replay baseline. Verification: Python 3.12 pytest tldw_Server_API/tests/RPG/test_rpg_{continuity,db,service,api,schemas}.py (98 passed). TestClient returned 201, 404, 409 and 422 as expected. OpenAPI regenerated. Ruff, diff check and Bandit on changed application code clean. No live model needed.
Previously TASK-16461 on the local RPG branch. Renumbered during dev integration to keep the upstream task distinct.
RPG work previously recorded as TASK-16476 was renumbered during PR 5832 integration to preserve the separate dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Continue a campaign at an exact checkpoint and replay changes independently while preserving fresh-session behavior.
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
