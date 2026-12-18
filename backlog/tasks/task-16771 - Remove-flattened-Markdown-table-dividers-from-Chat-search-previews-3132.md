---
id: TASK-16771
title: Remove flattened Markdown table dividers from Chat search previews (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat search turns line breaks into spaces before returning matches. Keep the text of a table in shared search previews without reading alignment markers or showing raw pipes between cells.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Format flattened bordered tables including clipped excerpts, keeping matches and surrounding text.
- [x] #2 Preserve literal pipes and dividers inside code and avoid changing ordinary prose or non-table previews.
- [x] #3 Verify the shared formatter, WebUI saved Chat rows and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the shared preview utility with the existing one-line Chat search response. The server joins whitespace before selecting a match window.
Seven new examples first reproduced raw alignment markers. Vitest run plain-text-preview ServerChatRow.match-snippet Sidebar.server-only-history Markdown.surfaces TableBlock.semantics passed 156 tests across five files. Playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'saved Chat keeps the current result' --workers=1 --retries=0 passed at 390px and 1440px. Shared hooks lint passed on 7035 files. Scoped UI tsc, strict TypeScript, strict ratchet and git diff --check passed. No Python for Bandit. The formatter relies on an intact bordered separator because flattened text loses line boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recognize a Markdown alignment row between adjacent table borders in a flattened search excerpt. Keep the words, code, clipped ends and search match while omitting the divider.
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
