---
id: TASK-15704
title: Use plain-text chat search previews
status: Done
labels:
- chat
- frontend
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/superpowers/plans/2026-10-03-notes-chat-ux-remediation-plan.md
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/3725
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the chat search part of N26 in GitHub issue #3132. Use the shared plain-text preview formatter for the server excerpts shown in saved chat history, the extension side panel, and the WebUI command palette.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat search shows readable excerpts in the saved-chat sidebar, extension side panel, and command palette.
- [x] #2 Preserve the server-selected excerpt window, readable code content, and the existing ability to open each result. Empty excerpts leave the title-only result usable.
- [x] #3 Exercise the three presentation paths and the shared preview helper with focused regressions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Formatting stays with the shared UI preview utility and uses the server’s existing search excerpt and response contract.
Verified all three production entry points through regression tests that failed on the raw Markdown fixtures. Review regressions cover flattened and left-clipped fences, literal inline code, link destinations, and the full server-selected window after table text expands.
All 424 focused Vitest tests passed in 26 files. Scoped ESLint passed. Independent review verified the added literal cases and compared 76 Notes previews against the base with matching output.
Chromium verified the WebUI history preview text and tooltip, and the final packaged Chrome side-panel search smoke passed. The WebUI fixture timed out waiting for the command palette to open. Its preview and route behavior passed the command palette Vitest tests.
The shared UI package typecheck produced only the two existing Watchlists test diagnostics, identical to the baseline. Bandit found no Python files or findings in the touched UI scope.
None of the eight changed UI and test files overlapped the paginated open dev pull request paths checked before implementation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared plain-text formatter for the server’s selected chat search excerpts in history, the extension side panel, and the WebUI command palette. Preserve searchable link destinations and literal code, including where a clipped excerpt starts inside a fence. Use the server’s excerpt as the match window.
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
