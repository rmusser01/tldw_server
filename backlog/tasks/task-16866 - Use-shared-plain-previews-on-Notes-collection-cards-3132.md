---
id: TASK-16866
title: Use shared plain previews on Notes collection cards (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Collection cards show raw Markdown and duplicate note titles. Bring the cards into line with other Notes previews without changing stored text.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared Markdown preview utility for server excerpts and full-note fallbacks, hiding knowledge metadata and duplicate titles.
- [x] #2 Preserve readable multi-line summaries and prevent narrow overflow while keeping opening and removal actions usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing plain preview and knowledge provenance helpers without changing note storage. bunx vitest run --maxWorkers=2 NotesListPanel NotesSidebar plain-text-preview knowledge-note-provenance NotesDockPanel.stage1.accessibility chat-notes-color-classes.guard.test.ts drift-rules.test.ts passed 347 tests. Playwright Chrome with seeded data and secondary controls mocked verified multi-line excerpts, clipped metadata, long-token wrapping and independent opening and removal at 320/375/768/1024/1920 on fine and coarse pointers. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use plain multi-line collection previews for server excerpts and full notes, omit repeated titles and metadata, and wrap long words.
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
