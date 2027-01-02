---
id: TASK-17775
title: Record which text a source's chunks were made from before enabling workspace
  vector indexing
status: To Do
labels:
- rag
- media
- workspaces
dependencies:
- TASK-12020.45
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
REQUIRED before WORKSPACE_VECTOR_INDEX_ENABLED is turned on for users. chunks_are_outdated in chunks_repository.py infers from offsets and version history whether chunks match the current text. It cannot tell in every case, so a person can be offered a paid index of old text, or refused one for current text. Store evidence of the split text (such as its hash) when chunks are written, and compare that instead. Found in the TASK-12020.45 Task 7 reviews.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every path that writes MediaChunks records which text they were made from, on SQLite and PostgreSQL, and ordinary embedding cannot change that record
- [ ] #2 A draft that was newest when the source was split and is made current later is not offered for indexing until it is split again; same for a Chatbook export and import of an unprocessed append, and for copies made before this change
- [ ] #3 Unedited text is never refused: JSON, XML and other chunks without offsets, and text with a direction mark or control character at a sentence end, after draft, split and saved analysis
- [ ] #4 The inference in chunks_are_outdated is removed, or kept only for chunks without a record and documented as such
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
