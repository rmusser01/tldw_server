---
id: TASK-15949
title: Use shared typography in the Notes list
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
Continue N25 in GitHub #3132 by adopting the shared caption token for Notes list dates, tags, export status and actions, empty states, and load-error details.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The listed text roles use the shared caption size with existing actions and disclosure behavior.
- [x] #2 Representative list and feedback states follow theme caption sizing at narrow and wider widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Notes list adopts the existing shared caption token.
Verified on remote dev at b86fc7bbe4. Four focused tests first failed on missing caption tokens. All 83 tests across 19 Notes list and responsive suites passed after the migration. Chromium verified populated, exporting, empty, and load-error fixtures at 360 and 1280 px with 12 and 14 px caption settings in both clients. The export action reached the selected size after its existing CSS transition. WebUI typechecking, the Impeccable scan, and git diff --check passed. Scoped ESLint, shared UI typechecking, and the product-state verifier matched existing dev diagnostics. Bandit scanned zero Python lines in the TypeScript scope. The NotesListPanel change merged cleanly with the checked heads of #3763 and #4038.
Pull request: https://github.com/rmusser01/tldw_server/pull/4047
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced 13 fixed font sizes in the Notes list and its feedback components. Dates, tags, export progress, status badges, and request details share the caption size.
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
