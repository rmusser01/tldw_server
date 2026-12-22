---
id: TASK-17059
title: Carry the Stage 1 review leftovers into Disagreement Explorer storage and jobs
status: To Do
created_date: 2026-12-22 21:32
dependencies:
- TASK-17057
labels:
- research-workspace
- studio
references:
- Docs/superpowers/plans/2026-12-17-disagreement-explorer.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Smaller findings from the Stage 1 review that belong with storage, jobs or display.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The stored input fingerprint includes the question, the owner's scope and the local entailment model setting.
- [ ] #2 Texts that differ only in spacing count as one original, and unknown independence is shown.
- [ ] #3 A second link to an unavailable document is reported as unavailable, not duplicate.
- [ ] #4 Long limitations are kept or marked as shortened instead of dropped.
- [ ] #5 One refused or over-quota source marks that source incomplete without losing the rest, and extraction follows the engine's deadline, throttling and usage budget.
- [ ] #6 Scope that differs only in wording, such as percent and %, is not presented as a known difference.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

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
