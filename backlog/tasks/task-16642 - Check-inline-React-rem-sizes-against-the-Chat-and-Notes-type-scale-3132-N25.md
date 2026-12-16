---
id: TASK-16642
title: Check inline React rem sizes against the Chat and Notes type scale (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace lint gate currently misses fixed root-relative sizes in React styles despite rejecting equivalent Tailwind utilities.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report inline rem literals with correct source locations, including conditional and resolved styles.
- [x] #2 Preserve named variables, relative em, overridden declarations and existing CSS behavior in both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing fixed-size lint rule and CI guard. Red fixture returned zero of two expected locations. cd apps/packages/ui && bunx vitest run --maxWorkers=2 drift-rules drift-cli chat-notes-color-classes.guard.test.ts passed 134 tests including both client scans. node scripts/verify-design-system-drift.mjs --output /private/tmp/drift642.json completed and found 18 inline rem sizes, all in unrelated Admin components. No changes there. Shared hooks lint passed 7012 files with zero failures, strict TypeScript and the 25-file strict ratchet passed. No Python or runtime UI changes for Bandit or browser testing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check React inline font sizes with the same fixed px and rem pattern used for Tailwind. Keep raw stylesheet rules, relative em, overridden styles and theme variables unchanged.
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
