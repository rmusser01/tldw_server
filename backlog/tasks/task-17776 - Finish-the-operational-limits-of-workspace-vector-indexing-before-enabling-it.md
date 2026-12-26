---
id: TASK-17776
title: Finish the operational limits of workspace vector indexing before enabling
  it
status: To Do
labels:
- rag
- jobs
- workspaces
dependencies:
- TASK-12020.45
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Postponed by the TASK-12020.45 Task 7 reviews because none matter while WORKSPACE_VECTOR_INDEX_ENABLED is off. Needed before it is turned on for users.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Attempts and epochs expire: mark_vector_removed and prune_vector_attempts have production callers, and pruning works in bounded pages
- [ ] #2 Workspace status and context reads do not load each source's full chunk text, and the document version comparison is bounded
- [ ] #3 The source text is checked again after the query is embedded, so an edit during a search cannot return vectors of the old text
- [ ] #4 Queued work can be cancelled after its source row is gone, and the warning about a possible earlier charge survives pruning of the Jobs row
- [ ] #5 No log names the embedding endpoint, including the httpx INFO request line
- [ ] #6 Tests cover the strict outbound profile with a configured local_api endpoint, a missing Jobs ledger table, and state changes between the two recovery reads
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
