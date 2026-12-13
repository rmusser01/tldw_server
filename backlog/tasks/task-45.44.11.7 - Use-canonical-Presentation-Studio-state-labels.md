---
id: TASK-45.44.11.7
title: Use canonical Presentation Studio state labels
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear six canonical label findings from the Presentation Studio standalone generation form under https://github.com/rmusser01/tldw_server/issues/1668. Use the shared auth-required label for recovery and the shared unavailable fallback for five generation metadata fields. Preserve current visible copy, submission gating, and recovery controls. No baseline or guard edits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared registry for the sign-in status and all five missing metadata values.
- [x] #2 Preserve submission gating and recovery controls in focused rendered tests.
- [x] #3 Verify the six findings are clear without changing the baseline or guard.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reused the state registry for the sign-in recovery badge and five missing provider, model, adapter, endpoint, and revision values. Rendered tests prove both labels come from the registry while submission stays disabled and Resume remains available. All 117 focused tests passed across three suites. Both changed TSX files type-check with no new ESLint findings. The guard clears exactly six blockers with no baseline edits, leaving five Persona Video Pack findings in the area. Bandit not applicable: no Python code changed.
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
