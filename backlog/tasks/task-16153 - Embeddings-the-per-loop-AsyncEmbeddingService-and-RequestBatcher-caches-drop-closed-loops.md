---
id: TASK-16153
title: 'Embeddings: the per-loop AsyncEmbeddingService and RequestBatcher caches drop
  closed loops'
status: To Do
created_date: 2026-12-10 15:39
labels:
- embeddings
- backend
- bug
- follow-up
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the TASK-13950.222 PR L1 clean review (pre-existing). async_embeddings._async_services and request_batching._batchers_by_loop are WeakKeyDictionary[loop, ...], but the value keeps the loop alive (its client's keep-alive transport refers back to the loop), so the weak key never clears. Each transient loop on the engine path (asyncio.run per Workflows run, per recipe-tuning sample) leaks one service or batcher with its client, socket and loop. L1 fixed the same leak in ConnectionPoolManager by pruning closed loops under the lock in _for_running_loop; these two caches need the same.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both caches drop entries whose loop is closed, under their lock, before lookup
- [ ] #2 A test runs N short asyncio.run calls through each cache and asserts it holds no closed loop afterwards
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
