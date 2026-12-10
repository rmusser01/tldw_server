---
id: TASK-16166
title: Resolve remaining standalone admin Vitest baseline regressions
status: In Progress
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
- [ ] #1 Reproduce residual failures and verify each affected behavior.
- [ ] #2 Run the complete standalone admin Vitest suite on the integration branch and record the totals.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Related audit PR 4170. The historical baseline was 795 of 835 passed at bed3886c, and the remediation base abf356d7 had 851 of 891 passed.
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
