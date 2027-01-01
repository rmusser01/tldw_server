---
id: TASK-16157
title: 'CI: the embeddings call-graph scan sees sync helpers and aliased callbacks'
status: To Do
created_date: 2026-12-10 15:40
labels:
- ci
- embeddings
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-13950.222 PR L2 added Helper_Scripts/ci/embeddings_call_graph.py (fails a synchronous embedding call reached on an event loop). Two blind spots: (1) its UNRESOLVED list reads only async frames, so a value typed Any in a sync helper hides the chain; KanbanDBRetriever.retrieve -> _vector_search -> get_vector_search() (typed Any) was missed until the L2 review, and was fixed by typing the getter. (2) A callback bound through a local alias (cb = _cb, then handed to to_thread) is missing from the OFFLOADED listing (informational; not reported on-loop).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An Any-typed call in a sync frame reachable from an async frame is listed as unresolved
- [ ] #2 The selftest has a case for each blind spot and fails without the fix
- [ ] #3 The scan's run time stays under 60 s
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
