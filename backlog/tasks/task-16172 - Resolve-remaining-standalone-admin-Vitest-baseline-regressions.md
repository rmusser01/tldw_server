---
id: TASK-16172
title: Resolve remaining standalone admin Vitest baseline regressions
status: Done
labels:
- admin-ui
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the residual failures from the documented 40-case standalone admin Vitest baseline alongside the individual audit remediations. Verify the intended UI behavior against the existing design and contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce residual failures and verify each affected behavior.
- [x] #2 Run the complete standalone admin Vitest suite on the integration branch and record the totals.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Related audit PR 4170. The historical baseline was 795 of 835 passed at bed3886c, and the remediation base abf356d7 had 851 of 891 passed.
The original Vitest report had 40 failures in 16 files at the start of remediation. At completion, 34 of the 40 pass under their original full test names. Five Resource Governor cases now exercise the supported policy form, keyed writes and bounded audience lookup. The global error case checks the color scheme actually used for its accessible retry control. The complete Node 22 suite ran 1,111 assertions across 174 files, with zero failures, skips or todos. The seven accessibility suites passed all 71 checks. TypeScript passed. ESLint reported three existing warnings and no errors. The residual changes were to the standalone frontend; the combined production Python change set was checked separately with Bandit.
PR #4497. Renumbered to avoid a task in another open PR. Earlier remediation commits refer to this record as TASK-16166.
The final integration run includes the additional organization-restoration regression. All 1,112 tests passed across 174 files, with zero failed, skipped or todo cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved all 40 pre-existing standalone admin Vitest failures. The original audit recorded 795 passing and 40 failing tests. The starting dev revision reproduced 851 passing and the same 40 failing tests. The final suite passed all 1,112 tests in 174 files, including 71 accessibility checks. Six of the original regressions now exercise the current Resource Governor and dark-mode contracts.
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
