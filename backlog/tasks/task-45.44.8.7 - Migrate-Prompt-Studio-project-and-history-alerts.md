---
id: TASK-45.44.8.7
title: Migrate Prompt Studio project and history alerts
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear eight blocked AntD Alert findings in Prompt Studio under https://github.com/rmusser01/tldw_server/issues/1665. Migrate the project picker lookup error and seven saved-run history notices to shared Alert. Preserve read scopes, Refresh, original-version snapshots, and current copy. Leave baseline rows and the canonical-label findings unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared Alert for the project picker lookup error and all seven history notices.
- [x] #2 Cover the rendered error states while preserving lookup gating, Refresh, and saved templates.
- [x] #3 Clear exactly eight guard findings without editing the baseline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the project lookup failure and seven saved-run history notices to shared Alert. Extended existing rendered tests to cover the picker error gate, owner and list failures, Refresh, run errors, and failed or unavailable original-version previews. All 76 focused tests passed across four files. The four changed TSX files type-check with no new ESLint diagnostics. Prompt Studio guard findings fell from 16 to 8; the eight remaining findings are canonical state labels. The guard exits 1 for other existing findings and the baseline is unchanged. Bandit not applicable: no Python code changed.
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
