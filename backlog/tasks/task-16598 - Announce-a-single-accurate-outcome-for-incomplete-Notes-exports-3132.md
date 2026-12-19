---
id: TASK-16598
title: Announce a single accurate outcome for incomplete Notes exports (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A failed page is discarded and a partial export triggers both a technical warning and a success toast. Preserve recovery guidance and announce the actual outcome once across all matching-note formats.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Partial files produce a localized warning with counts and shared request recovery, without a competing success announcement.
- [x] #2 Verify complete, cancelled, empty, capped and short exports and both clients' English copy.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Combines existing matching-note export paths using the shared request recovery helper and live toast wrapper. Six initial failures reproduced false success on incomplete files, then a separate failing test captured missing matches reported as empty. bunx vitest run --maxWorkers=2 useNotesExport NotesManagerPage.stage35 NotesManagerPage.stage30 NotesManagerPage.stage31 NotesManagerPage.stage37 NotesManagerPage.stage45 NotesListPanel.stage46 export-utils.test.ts server-error-message.test.ts LiveAnnouncer useAntdMessage passed 113 tests across 13 files. Copy lint and 7 tests, locale parity, strict TS, strict ratchet, scoped UI TS, shared UI lint and git diff checks passed after pruning one unused explicit-any suppression. Chrome node /private/tmp/work598/browser.cjs passed six checks with real downloads and live regions using WebUI and extension styles and simulated filtered paging. Confirmed each format saved 100 of 250 notes with a single polite warning, recovery guidance and no success toast. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give partial Markdown, CSV and JSON downloads one localized warning with counts and actionable recovery. Report repeated pages, export limits and missing matches truthfully while preserving complete, cancelled and empty outcomes.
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
