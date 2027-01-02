---
id: TASK-16673
title: Preserve the matched occurrence in command palette Notes previews (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The palette checks whether words occur anywhere after Markdown formatting. This can hide a matched link destination if the same word appears elsewhere. Share the Notes list formatter and retain usable segments from partial responses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Note list and palette use the same occurrence-aware Markdown preview logic.
- [x] #2 Matched destinations remain visible even when link labels or other text repeat the same word.
- [x] #3 Formatted descriptions, malformed segment handling, and navigation to the original note are covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing Notes search formatter is reused without changing API or storage. Three failing cases reproduced before implementation. In apps/packages/ui, bunx vitest run --maxWorkers=2 CommandPalette command-palette-content-providers.xp06 NotesListPanel.nl07.search-snippet plain-text-preview.test passed 192 tests in 10 files. Playwright Chromium in an isolated fixture with project Tailwind styles, simulated API results and MemoryRouter verified the actual palette and providers at 390 and 1280px. Long Chat and Notes descriptions retained the trailing match on multiple lines without horizontal overflow and ArrowDown then Enter routed to /notes?note=42. Passed node scripts/check-chat-notes-copy.mjs origin/dev, scoped tsc -p /private/tmp/work673/tsconfig.json, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The command palette and Notes list preserve the specific text matched by the server, including repeated words inside links. Chat and Notes result descriptions wrap to keep trailing matches visible.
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
