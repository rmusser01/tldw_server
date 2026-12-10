---
id: TASK-45.44.6.12
title: Clear Settings design-system blockers
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear all eleven current Settings and account/security product-state blockers under https://github.com/rmusser01/tldw_server/issues/1663. Migrate affected connection settings, TTS mode, and audio installer alerts to the shared Alert. Preserve translated copy, live-region intent, dismissal, Retry, and remedy lists. Do not edit the baseline or other settings behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared alerts for all three blocked Settings surfaces.
- [x] #2 Preserve warning and error text, dismiss and retry controls, and installer lists with focused coverage.
- [x] #3 Verify 11 to zero blocked findings in the area without changing the baseline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cleared all eleven blocked Alert findings across connection settings, TTS mode, and the audio installer. The related ElevenLabs test result also uses shared Alert so AntD Alert imports are gone from all three files. Tests verify dismissible notices, settings and provider retries, the unsaved navigation guard, installer access messages, and install and remediation lists. All 191 focused tests passed across nine files. Six changed TSX files type-check with no new ESLint findings. Settings guard counts are 0 blocked / 3 active / 11 stale on this branch with no baseline changes; #4503 handles the active exceptions separately. The full guard still reports 51 unrelated blockers. Bandit not applicable: no Python code changed.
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
