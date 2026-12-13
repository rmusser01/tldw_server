---
id: TASK-16396
title: 'GitHub #3132: Separate Notes document rendering from Chat compatibility'
status: Done
labels:
- frontend
- markdown
- accessibility
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4448
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the N26 renderer variants through the existing shared Markdown component. Give the Notes preview its standard document rendering under any saved Chat compatibility setting, preserve message and compact rendering, and verify the common rendering contract with one mixed fixture.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Notes preview keeps accessible tables, code, checklists, ordered lists, and math when Chat uses SillyTavern compatibility.
- [x] #2 Regular Chat keeps its chosen rendering mode and the compact greeting uses the shared compact variant.
- [x] #3 A shared fixture exercises the mixed Markdown contract through message, document, and compact rendering.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: the existing shared renderer and N26 design govern this view configuration. The change carries no new durable architecture decision.
119 focused tests passed across 16 suites. The two large-preview tests first timed out and passed in isolation with the standard timeout. The mixed fixture reproduced the compatibility-mode table gap and compact-layout gap before the fix.
Chromium exercised production Markdown and MarkdownPreview with both Chat preferences at 360 and 900 pixels. Verified narrow table reflow, column headers, keyboard access to table controls, fenced code, inline code, ordered lists, checklists and math.
Scoped ESLint and git diff --check passed. TypeScript reproduced the 32 dev diagnostics. The changed Markdown files added no conflict to drafts #4038, #3994 or #4446. Bandit was inapplicable to the TypeScript and Markdown scope.
Rebased #4448 onto c2debac59f. Renumbered from TASK-16156 because dev uses that ID for another task. New ID TASK-16396. Reviewed document Markdown preview rendering and its callers. 26 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes preview uses the shared document Markdown variant and retains tables, code, lists and math under either Chat preference. Chat preserves its chosen compatibility mode, including the compact greeting layout. One mixed fixture covers message, document and compact Markdown.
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
