---
id: TASK-16477
title: Isolate Watchlists audio dependencies during mixed test collection
status: In Progress
labels:
- backend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-15721.2698 and TASK-15721.2714 compatibility run exposed a Watchlists conftest stub that masks installed Torch and breaks unrelated Echo speech tests in the same pytest process. Keep Watchlists collection independent from the global audio import state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Collecting Watchlists tests leaves optional audio dependencies intact.
- [x] #2 Watchlists and Echo regressions pass in a single pytest process.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Related to TASK-15721.2698 and TASK-15721.2714. Reproduce the import leak on dev, remove test-only global module replacements, then run both suites together. Reviewed Docs/ADR/README.md. No new ADR needed for test isolation without production behavior changes.
On dev at 021cd35003 the isolation regression failed before the fix. Removed all three unused import-time stubs. 101 tests passed on dev with mixed Watchlists, Echo and Infrastructure suites together. A separate run combining the changed test modules from #5645, #5514, #5527 and #5394 moved from 286 passes and five Echo fixture errors to 291 passes without skips. The isolated groups also passed individually. Ruff, Black, diff checks and scoped Bandit ran. The only additional Bandit result was a B101 test assertion. No production code or user documentation changed. Review and merge pending.
Published for review in https://github.com/rmusser01/tldw_server/pull/5822.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Watchlists test collection leaves Torch, faster_whisper and Transformers alone. An isolation regression exercises collection with those modules initially unloaded and restores the process state even on failure.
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
