---
id: TASK-17746
title: Phase 17 reconcile admin UI regression suite
status: Done
labels:
- testing
- admin-ui
dependencies:
- TASK-16954
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Investigate failures seen with frozen admin dependencies. Align outdated fixtures with live components, retain behavior assertions, verify targeted fixes and rerun. ADR required: no. Test maintenance.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Confirm admin regressions against the locked dependency tree
- [x] #2 Repair confirmed causes and rerun
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduce against the frozen Bun install. Verify privileged confirmations and current rendered behavior before adjusting fixtures. No ADR change.
Locked dependencies in a clean copy reproduced 40 failed assertions and one absent external fixture. Fixed unused confirm hooks, IDs, stale filters, token labels, dormant state, tests and Vite config. Complete admin suite passed (840/840 across 150 files), then final touched-page run passed (62/62) with the revised import.meta.dirname alias and no Vite config warning. ESLint reported existing rules outside this patch. Bandit does not apply to frontend-only files.
Renumbered from TASK-16955 when dev was merged on 2026-12-22, because dev had taken that number. Commits made before the merge cite TASK-16955.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updated admin UI and its test fixtures to preserve existing privileged actions and verify actual controls, accessibility and validation. No new ADR or deployment changes.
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
