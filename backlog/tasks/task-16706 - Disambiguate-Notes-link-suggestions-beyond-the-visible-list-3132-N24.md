---
id: TASK-16706
title: Disambiguate Notes link suggestions beyond the visible list (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Markdown, Rich and Notes Dock count duplicate titles after limiting suggestions to eight. Share candidate handling so a hidden duplicate cannot redirect an explicit choice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Count distinct matching note IDs before excluding the current note and limiting the eight displayed options.
- [x] #2 Expose and insert the chosen ID when another known title collides, keeping unambiguous links readable.
- [x] #3 Verify all three consumers and browser keyboard behavior with frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Consolidate duplicate detection in the existing Notes wikilink utility while keeping the current search API and suggestion order.
All three regression tests initially showed just the title in the accessible name. From apps/packages/ui, vitest run --maxWorkers=2 NotesDockPanel useComposerCombobox NotesManagerPage.stage7.wikilinks WikilinkSuggestionList useNotesWikilinks wikilinks.test.ts chat-notes-color-classes.guard.test.ts passed 161 tests in 13 files. From apps/tldw-frontend, playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 -g 'Quick note distinguishes|late title search' passed 3 cases with simulated API results. Shared hooks, strict TS, ratchet, scoped TS, copy lint against origin/dev and diff checks passed. Only duplicates among available candidates can be detected. No change to server search limits or UUID link syntax. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share title matching, deduplication and identification across Markdown, Rich and Quick note. Use the selected UUID for known duplicate titles even when the other match falls below the eight visible rows.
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
