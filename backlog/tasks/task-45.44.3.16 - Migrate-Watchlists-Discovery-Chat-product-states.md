---
id: TASK-45.44.3.16
title: Migrate Watchlists Discovery Chat product states
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the Watchlists Discovery Chat availability notices and capability and verified-feed status tags to the shared Alert and Badge under https://github.com/rmusser01/tldw_server/issues/1660. Preserve translations, provider link navigation, error dismissal, and capability tooltips. Keep backend and Starter Lists changes out of scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alert and Badge for the three notices and capability and verified-feed status indicators.
- [x] #2 Keep the settings link, translated dismissal, and capability tooltips working.
- [x] #3 Verify all five Discovery Chat guard findings are cleared without baseline changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated three drawer notices and four capability and verified-feed status badges. Preserved the Settings -> Providers link and close behavior, translated dismiss action, and policy tooltips. Tool activity and source type tags remain unchanged. All 104 focused tests passed; the four changed TSX files type-check and lint cleanly. The live guard cleared five Discovery Chat findings without baseline changes (Jobs/Scheduler/Watchlists: 10 to 5 blocked; repository: 62 to 57). Remaining Watchlists findings are in Starter Lists. Bandit not applicable: no Python code changed.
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
