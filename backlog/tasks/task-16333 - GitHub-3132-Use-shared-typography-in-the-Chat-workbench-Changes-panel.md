---
id: TASK-16333
title: 'GitHub #3132: Use shared typography in the Chat workbench Changes panel'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4663
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply N25 typography and control sizes in the Changes tab. Let long paths and diff lines wrap so feedback and undo remain reachable in a narrow inspector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Changes panel uses the shared 14 px title, 12 px captions, and compact controls.
- [x] #2 Long file paths, code lines, feedback labels, and conflict text fit the panel at 320 px.
- [x] #3 Attempt and file selection, hunk feedback, and SHA-256 guarded undo still work through the existing controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442. No new ADR required. ADR-140 governs diff review, anchored feedback, and guarded undo. ADR-151 governs placement in the Chat workbench.

The panel uses the shared 14 px title, 12 px captions, and 28 or 32 px minimum control heights. File paths, diff lines, feedback, and undo conflict text wrap within narrow inspectors. Diff text remains monospace.

The focused typography assertion failed on dev. Chromium reproduced path and code overflow before implementation. After implementation, 14 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 820 and 900 × 760 px verified wrapping, contrast, attempt and file selection, hunk feedback, and guarded undo with synthetic fixtures in both themes. It also verified the narrow empty state. The separate test hunks from PRs #3071 and #4640 apply cleanly. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
