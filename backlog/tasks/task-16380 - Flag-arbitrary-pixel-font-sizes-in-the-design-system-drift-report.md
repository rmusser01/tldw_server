---
id: TASK-16380
title: Flag arbitrary pixel font sizes in the design-system drift report
status: Done
labels:
- frontend
- design-system
- ci
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/ADR/098-advisory-ui-design-drift-reporting.md
- https://github.com/rmusser01/tldw_server/pull/4198
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Cover the N25 typography lint requirement in #3132 with advisory findings for Tailwind text-[Npx] classes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report literal pixel font sizes in JSX and CSS @apply, including variants and leading modifiers.
- [x] #2 Named text sizes and semantic utilities are accepted, and findings stay advisory.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: use Docs/ADR/098-advisory-ui-design-drift-reporting.md. This extends the advisory inventory to the pixel font sizes identified by #3132 N25. Plan: reproduce the missing JSX and CSS findings, add the narrow utility rule, and verify the report artifact and successful exit.
Three new assertions reproduced missing JSX, CSS, and report artifact findings. All 181 Vitest checks for rules, tokens, report assembly, and CLI passed. The full four-root scan analyzed 3,909 files, reported 1,258 font-size findings, and exited successfully with no report errors. Scoped ESLint and Node syntax checks passed. Bandit found no Python files in the changed script scope.
Rebased #4198 onto 4fc7b4b34d. Renumbered from TASK-15995 because dev uses that ID for another task. New ID TASK-16380. Reviewed pixel size detection, type disambiguation and the report schema. 110 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The design-system drift report flags Tailwind classes with arbitrary pixel font sizes and points to the named type scale. It retains the advisory policy of ADR-098.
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
