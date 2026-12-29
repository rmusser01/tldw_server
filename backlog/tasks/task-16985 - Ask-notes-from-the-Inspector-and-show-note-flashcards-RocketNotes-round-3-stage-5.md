---
id: TASK-16985
title: Ask notes from the Inspector and show note flashcards (RocketNotes round 3,
  stage 5)
status: Done
labels:
- notes
- ux
- frontend
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 5 of Docs/superpowers/plans/2026-12-19-notes-rocketnotes-remediation.md (spec: Docs/Design/2026-12-19-notes-ux-review-rocketnotes.md). Fixes RN-ASK-01 and RN-STU-01, and the owner's decision on the ask panel: 'ask panel inside /notes'. ADR required: no (reuses the unified RAG search with sources ['notes']; flashcard list gains optional source_ref filters on an existing endpoint).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved note's Inspector has an Ask tab that answers from this note or all notes through the unified RAG search, shows cited sources as note links, inserts the cited answer into the note, and offers Open in Chat; failures show a retryable error and offline disables Ask (RN-ASK-01)
- [x] #2 GET /api/v1/flashcards accepts source_ref_type (media|message|note|manual) and source_ref_id filters for both items and total, and the note header's Study menu shows how many flashcards came from this note, fetched only when the menu opens (RN-STU-01)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stage 5 done: T14 Ask tab (ba3b067..14ee1a7) and T15 flashcard source filter + note count (f27cd8e..8b4e596), docs 6d33344. Unit and endpoint tests cover both ACs: Ask insert in Markdown and Rich modes checked against the Save PUT, error/offline states, source filters on list and total, lazy count fetch. Gates on 8b4e596: copy lint pass, shared-UI ESLint 0 failures, import cycles 0 failures, Bandit no findings on flashcard_store.py/endpoints/flashcards.py/test file, pre-commit pass. Known gaps: the full tests/Flashcards folder and a live Ask with a configured provider run in Task 16 after the rebase; OpenAPI fingerprint regenerates after the rebase. Status stays In Progress until the Task 16 live check.
Renumbered from TASK-16939, which collided with open PRs; this branch's commit subjects were reworded to TASK-16985.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stage 5 (RN-ASK-01, RN-STU-01) shipped. The Inspector gains an Ask tab that answers from this note or all notes with cited sources, keeps its answer across tab switches, warns when the latest edits are unsaved, and inserts an answer into the note on request; it sends enable_pre_retrieval_clarification false so 'this note' questions are answered, not met with a clarification prompt. Flashcards can be listed and counted by source note (source_ref_type/source_ref_id), and the Study menu shows how many cards were made from the open note. Live UAT on 2026-12-21 passed Ask focus, answer, insert+save, error and Retry, and the per-note card count at 1440, 1024 and 390 px with a mock LLM. The stacked-Ask layout below 1280 px (F3) and the screen-reader check are carried in TASK-16986.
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
