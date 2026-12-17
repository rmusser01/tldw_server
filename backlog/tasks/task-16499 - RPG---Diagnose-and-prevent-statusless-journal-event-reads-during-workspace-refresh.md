---
id: TASK-16499
title: RPG - Diagnose and prevent statusless journal event reads during workspace
  refresh
status: Done
labels:
- rpg
- webui
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16495 recorded one GM events read without HTTP status after 1073 ms. Reproduce with correlated browser request and cancellation evidence. Correct the source while preserving the default browser deadline, freshness and scope cancellation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Demonstrate the cause with a controlled failing regression and distinguish it from API errors and ordinary timeouts.
- [x] #2 Prevent superseded event reads while retaining fresh entries, retry and account or session isolation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Review existing journal lifecycle and ADR-345. No new architectural rule expected.
Trace full-query invalidation and changing journal page identities using deferred reads and real Chrome instrumentation.
Plan Docs/superpowers/plans/2026-12-16-rpg-journal-refresh.md. ADR assessment after consulting the index and proposed ADR-345: no new ADR needed. Bound the refresh to mutable queries while preserving the existing append-only history and cancellation boundaries.
Red test against 17d8db42105 saw GET window limits [4,4,5] after a note. Retry and unmount controls passed. A concurrent cold build exceeded the testing library one-second initial render wait once. Used the existing five-second workspace mount allowance for the new tests and reproduced the duplicate window. No application timeout changes.
Chrome duplicated fixed event windows, then canceled the old page at 2669 and 3010 ms while the API recorded 200. With the same probe delay after the fix only the new limit=4 window was requested, HTTP 200 in 2748 ms. Added regression, retry and unmount coverage. All 137 RPG and deadline tests passed with one worker after a parallel chat-link test timeout. ESLint, Prettier and scoped TypeScript checks passed. Bandit skipped both TSX files as non-Python. The temporary plan is consolidated in the replay report. Evidence and plan results in Docs/superpowers/evidence/TASK-16500/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep successful fixed journal windows and versioned snapshots static until their query keys change. Mutable session reads still refresh, failed reads retry and unmount still cancels. All seven live Chrome journal reads returned 200.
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
