---
id: TASK-16392
title: 'GitHub #3132: Use shared captions and labels in opt-in Chat composers'
status: Done
labels:
- frontend
- typography
- accessibility
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4441
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
N25 applies the shared UI scale across Chat. The composer variant picker and opt-in Split Brief and Radial Command layouts still hand-size small labels, format cues, and help text. Migrate these readable captions and uppercase labels to the existing semantic styles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The composer style picker uses the shared caption for explanation and feature details and the shared label for variant IDs and status.
- [x] #2 Split Brief uses the shared section-label and cost-caption styles. Radial Command uses the shared caption for the palette shortcut.
- [x] #3 Composer preferences, compact layout, and normal variant controls continue to work in the existing suites and browser preview.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Existing ADR-098 in Docs/ADR/098-advisory-ui-design-drift-reporting.md governs the shared caption and label choices. All 569 composer tests and the final 34 focused cases passed. Chromium verified computed sizes at 390 px and 1440 px, keyboard preference persistence, and both composer preview densities. Scoped ESLint matched an existing test warning. The 32 package-wide TypeScript diagnostics exactly match clean dev f6e5b560f1. Bandit applies to Python and this diff changes TypeScript and Backlog Markdown.
Rebased #4441 onto fefbdfe348. Renumbered from TASK-16152 because dev uses that ID for another task. New ID TASK-16392. Reviewed caption token use across the composer variants and settings. 34 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared label and caption styles to opt-in Chat composer settings, the Split Brief panel and cost label, and the Radial Command shortcut.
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
