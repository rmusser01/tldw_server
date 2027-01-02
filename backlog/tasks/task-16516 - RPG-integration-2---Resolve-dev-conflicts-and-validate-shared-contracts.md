---
id: TASK-16516
title: RPG integration 2 - Resolve dev conflicts and validate shared contracts
status: Done
labels:
- rpg
- integration
dependencies:
- TASK-16473
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve file conflicts and overlapping task and ADR identifiers without replacing unrelated changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile references, task identities, decision numbers and shared API artifacts as applicable.
- [x] #2 Verify that the merge has no outstanding conflicts and run relevant checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve the existing decisions and use ADR-059, ADR-069 and ADR-084 for task and API consistency.
The index has a merge conflict. Preserve accepted decisions 333 and 334. RPG proposals will use free identifiers. TASK-16461 overlaps dev and two further task IDs overlap open PRs. Renumber the three local RPG items with backlog-py, then update references.
Kept upstream decisions 333 and 334 byte-for-byte. RPG proposals now use 336 through 338. Renumbered continuity, chat and custom rules to TASK-16476, TASK-16524 and TASK-16525. Checked the 15 dependencies, canonical task format, unique IDs, ADR links, empty unmerged index and regenerated API contract. The focused multiplayer and chat run passed all 14 selected tests. Bandit reported zero findings on the RPG modules.
RPG work previously recorded as TASK-16474 was renumbered during PR 5832 integration to preserve the separate dev record.
The campaign continuity task from the prior integration is now TASK-16517 in PR 5832.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved the index conflict and identifier collisions. Regenerating the OpenAPI schema left the shared API artifacts unchanged.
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
