---
id: TASK-15942
title: Preserve runtime settings when concurrent cold configuration reads overlap
status: In Progress
labels:
- backend-audit
- configuration
references:
- https://github.com/rmusser01/tldw_server/pull/4272
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During verification of TASK-15721 on dev 87cd1eb0e5, two threads entered _LazyMapping._ensure while _data was None. Both ran the loader and assigned its result. A late cold read replaced a setting that had already been updated through the materialized mapping. In the existing SQLite claim cluster rebuild test the worker then opened its default vector directory, assigned zero claims instead of two and reported no embeddings. The interleaving also reproduces at the original audit revision. Protect publication of the lazy configuration proxies during first use and cache invalidation. Keep warm reads inexpensive and preserve failed-load retry and public mapping/attribute behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two overlapping cold readers obtain the same published mapping, and an override applied through that mapping remains visible to subsequent readers.
- [x] #2 Explicit cache reset and loader failure continue to permit a fresh successful load, including a reset overlapping initialization.
- [x] #3 Exercise the existing claims rebuild path with the shared configuration proxy and retain correct owner storage and assignment counts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce overlapping lazy reads, refresh/reset and compatibility in deterministic tests, protect publication and use a stable mapping per operation, then verify the native Claims worker and repository config tests. ADR required: no. Process-local cache synchronization preserves the existing configuration interfaces and ownership.
Seven initial red tests reproduced late overwrite, stale publication after clear/refresh, and indexing a cleared mapping. Follow-up regressions proved a detached mapping loses cold writes and that a loader which refreshes itself must terminate. The final focused proxy plus snapshot tests passed (22). Under the identical controlled real SQLite/Chroma WorkerSDK schedule, dev 87cd1eb0 returned completed/0 assigned/3 skipped/no_embeddings. The fix returned completed/2 assigned/1 skipped/1 cluster and preserved the last duplicate source plus its publication receipt. Production Bandit and test Bandit excluding pytest assertions reported no findings. Ruff on the test passed; the production module has the same 73 established diagnostics as origin/dev. The global statement ceiling remains 7. No new ADR or user-facing documentation is needed for this internal synchronization fix.
Opened regular PR #4272 against dev. The final full Config directory and snapshot cache suite passed 641 tests, including the route/provider hot-path policies. The backlog format ratchet passed 4 tests. The task remains In Progress pending review and integration.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both lazy configuration proxies now publish the first mapping from the current generation and return its reference for every mapping and attribute operation. A cold load crossing another thread’s invalidation retries, while a loader can refresh configuration itself. The existing Claims rebuild again locates its seeded vectors under the previously failing schedule.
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
