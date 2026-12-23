---
id: TASK-17059
title: Carry the Stage 1 review leftovers into Disagreement Explorer storage and jobs
status: Done
created_date: 2026-12-22 21:32
dependencies:
- TASK-17057
labels:
- research-workspace
- studio
references:
- Docs/superpowers/plans/2026-12-17-disagreement-explorer.md
updated_date: 2026-12-23 01:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Smaller findings from the Stage 1 review that belong with storage, jobs or display.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The stored input fingerprint includes the question, the owner's scope and the local entailment model setting.
- [x] #2 Texts that differ only in spacing count as one original, and unknown independence is shown.
- [x] #3 A second link to an unavailable document is reported as unavailable, not duplicate.
- [x] #4 Long limitations are kept or marked as shortened instead of dropped.
- [x] #5 One refused or over-quota source marks that source incomplete without losing the rest, and extraction follows the engine's deadline, throttling and usage budget.
- [x] #6 Scope that differs only in wording, such as percent and %, is not presented as a known difference.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Done with TASK-17060: criteria 1, 3, 4 and 6. Criterion 2 is half done: spacing no longer hides a copy, but showing unknown independence belongs to the Stage 4 screen. Criterion 5 is half done: a refused source is incomplete and the rest continue, but the deadline, throttling and usage budget belong to the Stage 3 job.
After the Stage 2 review, a timeout, a throttled call and any provider failure also cost only their own source or scope check. The overall deadline and usage budget still belong to the Stage 3 job.
Criterion 5 is done in TASK-17738: a refused, over-quota or unreadable source is incomplete and the rest survive, and extraction uses the engine deadline, throttling and usage record. Criterion 2 still needs the Stage 4 screen, which must show unknown independence.
Criterion 2 is done in TASK-17741: the coverage box of every result says that it is unknown whether the sources are independent of each other.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All six leftovers of the Stage 1 review are done, in TASK-17060, TASK-17738 and TASK-17741. The tests and the Bandit runs are recorded there.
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
