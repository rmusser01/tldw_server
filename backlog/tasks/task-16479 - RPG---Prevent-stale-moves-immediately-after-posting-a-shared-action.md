---
id: TASK-16479
title: RPG - Prevent stale moves immediately after posting a shared action
status: In Progress
labels:
- rpg
- bug
- frontend
dependencies:
- TASK-16475
references:
- Docs/superpowers/plans/2026-12-15-rpg-post-move-postgres.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep the shared tabletop and message cursor synchronized through a successful post. Preserve real competing edits and lost-access handling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reproduce a rapid post and move before the next poll and cover the fix with a regression test.
- [ ] #2 Use the committed cursor without duplicate writes or hidden competing changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The client keeps the existing shared projection and cursor contract in Docs/ADR/338-rpg-explicit-party-projection.md.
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
