---
id: TASK-17055
title: Renumber Research Radar tasks and ADRs that clash with other branches
status: Done
labels:
- research-radar
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seventeen Radar task numbers and all six proposed ADR numbers are also used by other open pull requests or local branches. Give the Radar copies unused numbers and update every reference.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No Radar task or ADR number is used by origin/dev, another open pull request or another local worktree
- [x] #2 Every link and reference in this branch points to the new numbers, and a table maps old numbers to new ones
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This only changes numbers; the six proposed decisions are unchanged. Scanned every file of 761 open pull requests, origin/dev and 93 local worktrees: no clash remains. Reversing the mapping reproduces the previous text of all 39 files, apart from the two passages that described the clash and one added note per renumbered task. All local links in the changed documents resolve. The mapping table is in Docs/Runbooks/research_radar_rehearsal_2026-12-21.md.
Documentation and task files only, so Bandit does not apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Radar tasks 16928-16953 that clashed are now TASK-17015 to TASK-17031, and proposed ADRs 343-348 are now 352-357. TASK-16946, TASK-17012 and TASK-17013 did not clash and keep their numbers.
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
