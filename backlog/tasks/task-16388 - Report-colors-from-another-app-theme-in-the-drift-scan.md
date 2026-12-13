---
id: TASK-16388
title: Report colors from another app theme in the drift scan
status: Done
labels:
- frontend
- design-system
- ci
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4226
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Report color utilities whose named token belongs to another product surface and is missing from the current Tailwind theme. This covers the original CC-12 failure mode in the existing advisory scan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The advisory report gives the source location of a known color token from another app theme.
- [x] #2 A locally declared color or an unresolved color configuration cannot be reported as missing.
- [x] #3 The report and CI follow the advisory policy in ADR-098.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-098 governs the existing static advisory report. Plan: confirm the compiler difference, verify fixtures for missing and locally declared palette entries, then run the report on the current repository.
Verification: 182 verifier tests passed. The full advisory scan located 261 references across seven names. Actual Tailwind output confirmed the names are absent in the WebUI and extension themes and available in admin. Lint and typecheck matched dev. Bandit found no Python in the touched scope.
Rebased #4226 onto fefbdfe348. Renumbered from TASK-16011 because dev uses that ID for another task. New ID TASK-16388. Reviewed the surface palette, classification and design-system drift rules. 85 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The advisory scanner locates color names borrowed from another app theme and accounts for local colors and named utilities before reporting a missing token.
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
