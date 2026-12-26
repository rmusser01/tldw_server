---
id: TASK-18286
title: Return claims monitoring settings and alerts on PostgreSQL instead of answering
  500
status: To Do
labels:
- claims
- postgresql
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PostgreSQL the claims monitoring configuration and alert endpoints save or read their row and then answer 500: created_at and updated_at come back as datetime objects while the response models declare strings, so FastAPI raises ResponseValidationError. SQLite returns text and is unaffected. Convert the timestamps in the shared row normalizers, as claim notifications already do. Found during the live check of https://github.com/rmusser01/tldw_server/pull/6073.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On PostgreSQL GET and PATCH /api/v1/claims/monitoring/config answer 200 with string timestamps
- [ ] #2 On PostgreSQL GET, POST and PATCH /api/v1/claims/alerts answer 200 with string timestamps
- [ ] #3 SQLite responses are unchanged
- [ ] #4 Endpoint tests run on SQLite and real PostgreSQL and fail on PostgreSQL without the fix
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
