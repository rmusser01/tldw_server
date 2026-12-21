---
id: TASK-16939
title: Ask notes from the Inspector and show note flashcards (RocketNotes round 3,
  stage 5)
status: In Progress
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
- [ ] #1 A saved note's Inspector has an Ask tab that answers from this note or all notes through the unified RAG search, shows cited sources as note links, inserts the cited answer into the note, and offers Open in Chat; failures show a retryable error and offline disables Ask (RN-ASK-01)
- [ ] #2 GET /api/v1/flashcards accepts source_ref_type (media|message|note|manual) and source_ref_id filters for both items and total, and the note header's Study menu shows how many flashcards came from this note, fetched only when the menu opens (RN-STU-01)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
