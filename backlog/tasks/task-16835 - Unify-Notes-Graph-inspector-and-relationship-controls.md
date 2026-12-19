---
id: TASK-16835
title: Unify Notes Graph inspector and relationship controls
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply #3132 N25 to inspector tabs, relationship actions, evidence and pagination. Distinguish repeated relationship types with the related note name in both views.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Relationship controls share the responsive toolbar scale and provide the counterpart title to assistive technology while preserving row selection and pagination focus.
- [x] #2 Inspector tabs, decisions and pagination stay operable on narrow screens, coarse pointers and desktop with long labels.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared responsive toolbar scale and React IDs for per-view relationships. Five red cases preceded the fix. bunx vitest run --maxWorkers=2 NotesGraph IconButton composer-toolbar-size-tokens chat-notes-color-classes.guard passed 309 tests. Chromium notes-graph-suggestions.spec.ts --grep 'names repeated relationship' passed with a local fixture at 1440 and 320px. Mounted Chrome at 320, 1024 (touch and desktop), and 1440 verified keyboard edge selection, long unbroken labels and 44/32px targets. Shared hooks, e2e ESLint, strict TS, ratchet, scoped tsc, diff, copy lint and five copy tests passed. No Python in touched paths.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share related note controls across the inspector and list. Describe each relationship with the note title and each note with its relationship types. Preserve pagination focus and wrap long actions.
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
