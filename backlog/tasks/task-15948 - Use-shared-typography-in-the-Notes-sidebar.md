---
id: TASK-15948
title: Use shared typography in the Notes sidebar
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by adopting the shared caption and section-label tokens in the Notes sidebar, its collapsible section controls, and its Collection picker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Sidebar hints, metadata, and badges use the caption token, and uppercase section labels use the label token.
- [x] #2 Representative sidebar text follows theme sizes at narrow and wider viewport widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Notes sidebar adopts existing role-based typography tokens.
Verified on dev at b86fc7bbe4. The three targeted assertions failed on missing typography tokens before the migration. All 58 focused Notes tests passed afterward, including sidebar, responsive layout, organization, and Connections coverage. Chromium verified List and Collection text, including the collapsed filter count, at 360 and 1280 px with default and enlarged typography in both clients. Scoped ESLint, WebUI typechecking, the Impeccable scan, and git diff --check passed. Shared UI typechecking and the product-state verifier matched the existing dev diagnostics. Bandit scanned zero Python lines in the touched TypeScript scope.
Pull request: https://github.com/rmusser01/tldw_server/pull/4047
Rebased #4047 onto f77d29e79b. Preserved the elevated badge, collection heading weight and updated control spacing. Verified the three additional fixed-size labels on the current sidebar use the caption role. All 113 tests in 29 sidebar, collection, list and collapsible section suites passed. ESLint reported five existing warnings and no errors. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced 19 fixed font sizes across NotesSidebar, CollapsibleSection, and NotesCollectionControls. Hints, metadata, and badges use the shared caption token. Uppercase section headings use the shared section-label token.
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
