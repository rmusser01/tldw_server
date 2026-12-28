---
id: TASK-17993
title: Honor a permanent retention policy for generated files that have an expiry
status: To Do
created_date: 2026-12-26 01:16
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while reviewing TASK-17990; the same on dev. A user can set retention_policy to permanent on a file that already has an expiry. The expiry stays, the API cannot clear it, and the hourly cleanup deletes the file at the original time.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A file marked permanent is never removed by expiry
- [ ] #2 The API can clear an expiry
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
