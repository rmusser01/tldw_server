---
id: TASK-15985
title: Preserve narrow Markdown table reflow during Chat search
status: Done
labels:
- frontend
- accessibility
- markdown
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4194
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep search-highlighted text-only column headings eligible for narrow Markdown table reflow in #3132 N26.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Searching for a column heading keeps the table stacked below the narrow breakpoint and retains its column labels.
- [x] #2 Interactive, rich, and spanning headers keep the existing accessible scroll layout.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is a compatibility fix in the existing shared Markdown table layout. Plan: reproduce a highlighted heading losing reflow, allow the inert search mark among text formatting, and verify the Markdown and narrow viewport paths.
The Markdown integration test reproduced the layout dropping data-stackable with a search-highlighted heading. All 29 focused Vitest tests passed. Three Chromium tests passed for light and dark mode at 390 pixels and for the 399/400 pixel boundary. Scoped lint passed with the three existing TableBlock warnings. Shared UI typecheck matched the 12 dev diagnostics. Bandit found no Python files in the touched frontend scope. This fix changes the existing renderer, so user documentation is unaffected.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A search match in a Markdown column heading preserves narrow table reflow, visible column labels, and the existing scroll behavior for interactive headers.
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
