---
id: TASK-16020
title: 'GitHub #3132: Reflow Markdown tables at the reading pane width'
status: Done
labels:
- frontend
- accessibility
- markdown
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4194
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
N26 and XS-14 specify stacked label and value rows below 400 px. The Markdown table uses the browser viewport, so a table in a narrow Chat or Notes pane can stay horizontally clipped. Use the visible scroll region width to apply the existing reflow and validate the existing highlighted-header draft.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A plain Markdown table in a 399 px region stacks even inside a wide browser, and a 400 px region retains the table layout.
- [x] #2 The breakpoint follows a live resize of the region. Stacked values retain their column labels and table semantics, including with a search-highlighted column heading.
- [x] #3 The wide and phone layout checks, shared parser tests, and interactive-header scroll fallback continue to pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required. The shared renderer retains its existing cutoff and eligibility rules. See IMPLEMENTATION_PLAN_issue_3132_table_pane_reflow.md. Chromium reproduced the 399 px bug before the patch. All 14 production Chat checks and 108 tests in 11 shared UI suites passed. A Chromium fixture checked plain, highlighted, and linked headings against both the WebUI and extension Tailwind styles. Shared UI lint and import cycle checks passed. Scoped ESLint returned three existing warnings, and TypeScript matched the 12 existing dev diagnostics. The diff contains no Python for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the measured table scroll region as the shared Markdown breakpoint. Eligible tables stack their labeled values at 399 px and return to the regular table layout at 400 px, including during live pane resizing. Interactive headers retain their scroll layout.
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
