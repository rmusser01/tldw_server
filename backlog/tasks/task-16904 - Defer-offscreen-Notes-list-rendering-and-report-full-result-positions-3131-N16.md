---
id: TASK-16904
title: Defer offscreen Notes list rendering and report full result positions (#3131
  N16)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reduce offscreen layout and paint work on larger Notes list pages while retaining native row focus and accurate position information.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Allow distant rows on large pages to skip rendering while retaining keyboard and bulk selection controls.
- [x] #2 Expose absolute row positions and the result count. Keep the footer range accurate on short pages.
- [x] #3 Verify with Notes tests and a Chromium fixture over 1000 notes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use browser rendering containment on existing list items without changing pagination, storage or the server contract.
Two tests initially failed for missing full result positions and missing rendering containment. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 NotesListPanel.ax03.keyboard-roving passed 11 tests and node_modules/.bin/vitest run --maxWorkers=1 --testTimeout=60000 NotesListPanel.stage17.large-list NotesListPanel.ns04.refresh-keeps-rows NotesListPanel.nl04.rows notes-list-keyboard passed 20. In local Playwright Chromium at 1440x760 with 1053 fixture notes, checkVisibility reported 78 skipped rows on page 1 and 79 on page 2 of 100 rows each. End, X, Home and pagination worked. Page 2 reported positions 101 to 200 of 1053. Extension compile, backlog ID and four format tests passed. No Python changes for Bandit. Browser rendering containment keeps React nodes mounted and does not change server pagination.
Shared UI lint, strict TypeScript, strict ratchet, WebUI typecheck and end-of-file-fixer passed.
Renumbered #5909 to keep the VN manifest task in #5908 distinct. Rechecked short page ranges, absolute row positions, and keyboard access to offscreen rows.
PR #5909 merge validation. The row class conflicts with #5893. Keep rendering containment independent of density, then verify position reporting, keyboard access and the merged styles. ADR-142 governs the Notes workspace. No new ADR required for existing CSS and pagination behavior.
Resolved the #5893 overlap by appending containment classes after selection styling, leaving padding independent. Verified 82 Notes list and keyboard tests, then 12 keyboard tests including the new 20-row case. The combined #5893 tree passed 16 focused tests. Local Chromium with 1,053 synthetic notes passed both on dev plus #5909 and with #5893 compact rows enabled via fixture storage. Verified deferred rendering, padding, End, X, Home, page 2, final page positions and range, and the 20/21 threshold. ESLint passed with zero warnings. Bandit reported no issues and no Python in scope. https://github.com/rmusser01/tldw_server/pull/5909
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Defer offscreen layout and paint on pages over 20 notes while keeping all keyboard targets mounted. Report absolute result positions and accurate short-page ranges. Keep rendering classes independent of row density.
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
