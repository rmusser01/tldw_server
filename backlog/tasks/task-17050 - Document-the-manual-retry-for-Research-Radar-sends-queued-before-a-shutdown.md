---
id: TASK-17050
title: Document the manual retry for Research Radar sends queued before a shutdown
status: To Do
labels:
- research-radar
- follow-up
dependencies:
- TASK-17053
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Sends queued when Radar is turned off need a manual retry after it is turned on again. The runbook does not say so.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The runbook lists the steps to find and retry these sends
- [ ] #2 A test shows that they are not sent without the retry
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
