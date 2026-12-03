---
id: TASK-15705
title: Stack Markdown table rows on narrow panels
status: Done
labels:
- frontend
- chat
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- Docs/superpowers/plans/2026-10-03-notes-chat-ux-remediation-plan.md
- https://github.com/rmusser01/tldw_server/pull/3728
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the below-400-pixel Markdown table reflow in N26 and XS-14 of GitHub issue #3132, using the existing shared table renderer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Below 400 CSS pixels, ordinary Markdown table rows show labeled values within the panel width.
- [x] #2 Keep the native table and column headers available to assistive technology, the in-cell links reachable, and Copy as CSV and View usable.
- [x] #3 At 400 CSS pixels and wider, the existing table layout and scrolling remain available. Complex tables and focusable header cells retain horizontal scrolling.
- [x] #4 Cover the behavior with focused tests and verify the reflow and table actions in a browser.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is a responsive layout change in the shared Markdown table component. The existing table, export formats, and renderer contract remain in use.
Tests reproduced the wide table at 390 pixels and missing per-cell labels. Review uncovered image loading text, duplicate KaTeX text, and authored row scope, all covered by regressions. The responsive layout applies to tables with ordinary text headers and unmerged cells.
213 focused Vitest tests passed in 13 files. Scoped ESLint and the repository’s design drift tests passed. Bandit ran over the touched scope, which has no Python files.
13 Chromium WebUI checks passed across all three chat message views, both themes, and the 399-to-400-pixel boundary. The packaged Chrome side-panel smoke passed after a synthetic streamed reply, with the link keyboard-focusable and a long unbroken value fitting within the table region.
The shared UI typecheck reported the same two Watchlists test diagnostics as the existing dev baseline. The design scan flagged existing typefaces and loading-status shimmer styles outside the new table rules.
Verified no touched path overlaps the paginated open dev pull requests checked before the change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Display Markdown tables as labeled rows below 400 CSS pixels using the shared renderer and stylesheet. Retain semantic column headers, keyboard access, and CSV values. Rich headers, authored row scopes, and spanning cells retain their scroll layout.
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
