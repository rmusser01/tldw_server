---
id: TASK-45.44.6.12
title: Clear Settings design-system blockers
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear all eleven current Settings and account/security product-state blockers under https://github.com/rmusser01/tldw_server/issues/1663. Migrate affected connection settings, TTS mode, and audio installer alerts to the shared Alert. Preserve translated copy, live-region intent, dismissal, Retry, and remedy lists. Remove three confirmed stale Audio Installer records without changing other baseline entries or Settings behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared alerts for all three blocked Settings surfaces.
- [x] #2 Preserve warning and error text, dismiss and retry controls, and installer lists with focused coverage.
- [x] #3 Verify 11 to zero blocked findings in the area and remove three stale Audio Installer records without adding a baseline merge conflict.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cleared eleven Alert blockers across connection settings, TTS mode, and Audio Installer while preserving notices, controls, and recovery behavior. The baseline follow-up removes only three stale Audio Installer records; keep the first and last records for #1663 because deleting them overlaps #4536 and draft #3020, respectively. On this branch, bun run verify:design-system-state reports Settings 0 blocked / 3 active / 11 stale before the follow-up and 0 / 3 / 8 after it. The existing 51 unrelated blockers cause exit 1; live finding IDs are identical. All 116 rerun guard, connection, TTS, and Audio Installer tests passed. The combined guard run with #4503 and #4536 reports 0 blocked / 0 active / 4 stale in Settings and clean baseline merges in all six orders. The follow-up changes baseline data only, so browser QA and Bandit do not apply.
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
