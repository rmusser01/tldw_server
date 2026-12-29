---
id: TASK-16902
title: Verify every missing asset in the cast starter manifest
status: Done
labels:
- tests
- vn-assets
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The authenticated cast API test expects only neutral sprites. The starter matrix also requires both backgrounds and the opening CG. Preserve the production manifest contract established in #5852.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify exactly five missing slots, their reasons and correct actor attribution through the authenticated API.
- [x] #2 Run the API and cast checks on dev and with the #5666 conflict resolution without changing production files.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced the same three additional missing assets on dev 0b704a9b4eb and the #5666 trial. Plan to verify the starter dimensions, check exact entries using the fixture character ID and verify both revisions. ADR required? No. This is a test-only correction for the existing v2 manifest.
Verified 93 API and cast cases on dev 0b704a9b4eb and 97 cases including linked previews on the #5666 integration. Bandit found only test assertions. Ruff found no new issues. No runtime or documentation changes and no skipped cases in these runs.
Tracking #5908. The earlier Watchlists parent in #5906 and Notes Graph #5907 concurrently allocated the original number. Renumbered to keep the test repair distinct.
Verified all five entries by key independent of list order. All 97 API, cast and task format checks passed. With #5666 and #5910, 100 API, cast and linked preview checks passed, including both appended diagnostics tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the five required slots independently of ordering, including exact fields, missing reasons and actor keys. Preserve the closing line so the operations tests on #5910 can be appended without a conflict.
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
