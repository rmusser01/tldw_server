---
id: TASK-16474
title: RPG integration 2 - Resolve dev conflicts and validate shared contracts
status: In Progress
labels:
- rpg
- integration
dependencies:
- TASK-16473
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve file conflicts and overlapping task and ADR identifiers without replacing unrelated changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reconcile references, task identities, decision numbers and shared API artifacts as applicable.
- [ ] #2 Verify that the merge has no outstanding conflicts and run relevant checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve the existing decisions and use ADR-059, ADR-069 and ADR-084 for task and API consistency.
The index has a merge conflict. Preserve accepted decisions 333 and 334. RPG proposals will use free identifiers. TASK-16461 overlaps dev and two further task IDs overlap open PRs. Renumber the three local RPG items with backlog-py, then update references.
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
