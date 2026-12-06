---
id: TASK-15944
title: Preserve code semantics in compact Markdown layouts
status: Done
labels:
- frontend
- markdown
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue #3132 N26 by giving plain, compact, and GitHub Markdown previews native code semantics. Keep source line breaks and indentation and preserve the current code theme and toolbar behavior for each variant.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain, compact, and GitHub fences expose preformatted code with the original indentation and line breaks.
- [x] #2 Compact and GitHub variants use shared highlighting markup and retain their existing layout, theme choices and copy controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The shared Markdown component gains native code markup within its existing plain, compact, and GitHub render variants. Each variant keeps its styling and theme behavior.
All three code role tests reproduced the old markup gap. The 71 focused shared Markdown and CodeBlock tests, two WebUI font-size tests, WebUI typecheck and scoped ESLint passed. Chromium verified each variant with WebUI and extension styles at 360 px. Bandit found no Python in the changed scope. Three-way file checks passed against the checked heads of PRs #3994 and #3071.
The shared UI typecheck matched all 12 test diagnostics on a clean checkout of the same dev revision.
Combined Markdown PR: https://github.com/rmusser01/tldw_server/pull/4038
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Plain, compact and GitHub Markdown fences use native preformatted code and preserve the original indentation, blank lines and literal text. The compact and GitHub layouts share syntax rendering and keep their theme and toolbar behavior.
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
