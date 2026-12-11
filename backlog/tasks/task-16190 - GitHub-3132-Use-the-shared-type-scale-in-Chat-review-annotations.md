---
id: TASK-16190
title: 'GitHub #3132: Use the shared type scale in Chat review annotations'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4609
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 Review annotations drawer migration. Use shared captions for quote labels, comments, controls, and anchor status. Keep long selected and saved quotes inside the drawer on a narrow viewport.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The drawer uses the shared 14 px title and 12 px caption styles.
- [x] #2 Long selected and saved quotes wrap at narrow widths and anchor status badges meet readable contrast in both themes.
- [x] #3 Creating, resolving, and deleting an annotation work through the existing drawer controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base 7b70e9f86133c1ddc60395b42769cf3d0be0620c. No new ADR required. ADR-139 governs local annotation storage and anchoring, and ADR-151 governs workbench placement. The drawer follows the shared type scale, selected and saved quotes wrap at narrow widths, and the re-anchored badge uses the foreground token for a tinted background.

The focused typography assertion failed before implementation. Chromium also measured the drawer notice at 11 px before implementation. After implementation, 15 focused Vitest tests and scoped ESLint passed. Chromium at 320 px and 900 px in light and dark themes verified the 14 px title, 12 px captions, quote wrapping, caption and badge contrast, and keyboard save, resolve, delete, and close.

Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
