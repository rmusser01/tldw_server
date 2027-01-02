---
id: TASK-16533
title: RPG - Resolve ChaCha runtime and request-overhead conflicts with dev on PR
  5832
status: Done
labels:
- rpg
- chacha
- integration
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Integrate origin/dev into the current RPG draft, reconcile the pooled owner changes with the shared initialization lifecycle and retain the tests for both. Verify the merged tree and publish on the existing PR for automatic checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep dev initialization, timeout and default setup protections together with RPG pooled owner reuse and preserve all branch tests.
- [x] #2 Verify both resolved files, the automatically merged media worker and targeted integration checks before pushing the draft.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR https://github.com/rmusser01/tldw_server/pull/5832. Related to TASK-16491 and TASK-15721.1821 through TASK-15721.1823. No new ADR is needed. Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md continues to govern PostgreSQL checkout ownership. Completed plan and results in Docs/superpowers/evidence/TASK-16533/README.md.
Integrated ca8d59c1870 with 598fad18843, then included 9a208afc3b5. The regression test first reproduced two probes for one cached owner on dev. Comparing both parents verified preservation of all non-overlapping changes. The auto-merged media worker keeps both startup offloading and OCR shutdown.
184 passed including PostgreSQL 18 RPG continuation and HTTP checkout lifecycle, 29 passed in the focused rerun with partial overlap, 34 passed for workflow metrics and backlog format, then 66 passed when rerunning the metrics alongside the new workflow research tests. No skips. Ruff, compilation, duplicate task and whitespace checks passed. Bandit flagged only assertions in tests. Remote checks follow the push at https://github.com/rmusser01/tldw_server/pull/5832/checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved both ChaCha conflicts. Two concurrent callers now share one pooled health probe and one replacement initialization even when a caller cancels. Preserved default-character setup, timeout and shutdown handling. Verified the merged draft locally for publication.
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
