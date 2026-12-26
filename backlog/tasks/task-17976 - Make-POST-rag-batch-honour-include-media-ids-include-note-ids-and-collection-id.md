---
id: TASK-17976
title: Make POST /rag/batch honour include_media_ids, include_note_ids and collection_id
status: In Progress
labels:
- rag
- api
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
UnifiedBatchRequest does not declare include_media_ids, include_note_ids or collection_id, so Pydantic drops them silently and a batch the caller scoped searches the whole library. The single-request endpoint (/rag/search) honours all three and resolves collection_id through the caller's own collections database. Found while fixing TASK-17921.

ADR check: ADR required: no. Reason: this makes the batch endpoint match the existing single-request contract and adds no new rule.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A batch naming include_media_ids or include_note_ids returns only the named items, proven with an excluded document that matches the query
- [ ] #2 collection_id limits a batch to the ready media of the caller's own collection, and an unknown collection answers 404 before any query runs
- [ ] #3 Both lists empty or absent still means the whole library, and an empty list beside a named list of the other kind does not widen the search
- [ ] #4 A resumed batch keeps the scope it was started with, and note IDs trigger the same permanent-deletion check as a notes source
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
