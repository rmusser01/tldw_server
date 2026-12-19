---
id: TASK-16770
title: Keep exact wikilink titles reachable in Notes suggestions (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Create note compares raw spaces and can offer duplicate notes when an existing title is normalized differently or outside the first eight matches. Align the shared suggestion picker with Notes link resolution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show exact normalized titles before partial matches even when they arrive beyond the display limit.
- [x] #2 Use consistent whitespace matching for title lookups and Create note while retaining original stored titles and draft content.
- [x] #3 Verify keyboard selection, focus restoration and disambiguation in both editors and Quick note.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse Notes title normalization and keep the same search endpoint, result cap and owner checks.
Initially both editors missed repeated spaces and source order omitted a ninth exact result. Vitest run NotesManagerPage.stage7.wikilinks Notes/__tests__/wikilinks.test.ts NotesDockPanel.stage1.accessibility WikilinkSuggestionList useNotesWikilinks useComposerCombobox chat-notes-color-classes.guard passed 115 tests. Chromium Playwright test e2e/smoke/workspace-trials.spec.ts -g 'late exact title|Create note by keyboard|selected wikilink|Quick note cancels' --workers=1 --retries=0 passed six Notes cases. Quick note timed out twice during Chat startup, then passed unchanged using TLDW_WEB_URL=http://localhost:18748/chat as the server readiness URL. Shared lint (7035 files), strict TypeScript, strict ratchet, scoped UI TypeScript and git diff --check passed. No Python for Bandit. Search considers returned candidates, with up to 20 per server query. Native speech checks remain separate.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rank exact normalized matches before the eight-option cutoff. When spacing differs, check both literal and collapsed queries under the same request scope, preserving original titles and distinct note IDs.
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
