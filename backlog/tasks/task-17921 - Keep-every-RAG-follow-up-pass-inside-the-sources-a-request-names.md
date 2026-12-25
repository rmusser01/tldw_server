---
id: TASK-17921
title: Keep every RAG follow-up pass inside the sources a request names
status: In Progress
created_date: 2026-12-25 22:04
labels:
- rag
- backend
- bug
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A unified RAG request can name its sources with include_media_ids and include_note_ids. The main search respects them, but the HyDE merge, the query rewrite loop, the numeric retry and per-claim retrieval search the owner's whole library, so an answer can use or cite documents the user excluded. The agentic pipeline has the same gap: naming only notes still searches all Media (and the reverse), and its numeric retry ignores the selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 HyDE merge, query rewrite loop, numeric retry and per-claim retrieval return only named Media and Notes when a request names sources
- [ ] #2 Agentic requests search only the source types whose items are named, and the agentic numeric retry stays inside that selection
- [ ] #3 An empty list beside a named list of the other kind never widens the search to the whole library
- [ ] #4 Requests that name no sources make the same retrieval calls as before; golden changes contain only the added scope arguments
- [ ] #5 Each case has a test with an excluded matching document that failed before the fix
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
