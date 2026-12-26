---
id: TASK-18286
title: Return claims monitoring settings and alerts on PostgreSQL instead of answering
  500
status: Done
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
- [x] #1 On PostgreSQL GET and PATCH /api/v1/claims/monitoring/config answer 200 with string timestamps
- [x] #2 On PostgreSQL GET, POST and PATCH /api/v1/claims/alerts answer 200 with string timestamps
- [x] #3 SQLite responses are unchanged
- [x] #4 Endpoint tests run on SQLite and real PostgreSQL and fail on PostgreSQL without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Bug fix inside the existing response contract; no new boundary, schema or policy.

Verification (Python 3.12, private PostgreSQL 18 in UTC): before the fix both new tests fail on PostgreSQL with ResponseValidationError and pass on SQLite. Live server: without the fix all six config and alert responses that return a row are 500 on PostgreSQL; with it they are 200, and SQLite keeps its text timestamps. Opus review: no critical or important findings; three minor ones fixed.

Not covered here, same fault on PostgreSQL: GET and POST /claims/clusters/{id}/links, GET /claims/review/metrics and GET /claims/analytics/dashboard answer 500 (reproduced). The review webhook payload in claims_notifications.py also carries datetimes (read in the code, not run).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The monitoring config and alert endpoints work on PostgreSQL: the two shared row normalizers convert created_at and updated_at with the conversion claim notifications already used, now one helper. SQLite responses are unchanged. Endpoint tests cover both databases.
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
