---
id: TASK-18347
title: Do not count an empty recipient list as an alert's email channel
status: To Do
labels:
- claims
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
_build_alert_channels in claims_service.py tests the stored email_recipients text for truth. A stored [] or {} is non-empty text, so it counts as an enabled email channel. A PATCH that clears an alert's only webhook can then pass the 'At least one channel must be enabled' check with no real recipient. No mail goes to a wrong address. Found in the Opus review of https://github.com/rmusser01/tldw_server/pull/6075; the behaviour is older than that PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Clearing the only webhook of an alert whose stored recipients are [] or {} answers 400
- [ ] #2 Alerts with real recipients keep their email channel
- [ ] #3 A test covers both on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
