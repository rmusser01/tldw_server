---
id: TASK-18286
title: Return claims rows with timestamps on PostgreSQL instead of answering 500
status: Done
labels:
- claims
- postgresql
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PostgreSQL several claims endpoints answer 500, and review notifications are lost: timestamps come back as datetime objects while the response models and JSON payloads need text. SQLite returns text and is unaffected. Convert them where claim notifications already did. Found during the live check of https://github.com/rmusser01/tldw_server/pull/6073; the scope grew from monitoring settings and alerts to every claims path with the same fault.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On PostgreSQL GET and PATCH /api/v1/claims/monitoring/config answer 200 with string timestamps
- [x] #2 On PostgreSQL GET, POST and PATCH /api/v1/claims/alerts answer 200 with string timestamps
- [x] #3 SQLite responses are unchanged
- [x] #4 Endpoint tests run on SQLite and real PostgreSQL and fail on PostgreSQL without the fix
- [x] #5 On PostgreSQL cluster links, review metrics and the analytics dashboard answer 200 with string timestamps
- [x] #6 On PostgreSQL reviewing one claim creates its notification and the review webhook is delivered
- [x] #7 Review metrics also work when an upgraded database holds report_date as DATE
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Bug fix inside the existing response contract; no new boundary, schema or policy.

Every new test fails on PostgreSQL before its fix and passes on both databases after (Python 3.12, private PostgreSQL 18 in UTC). Live servers: dev on PostgreSQL answers 500 on the config, alerts, links, metrics and dashboard endpoints, and one claim review stores no notification and sends no webhook. This branch answers 200, stores the notification and delivers the webhook, on PostgreSQL and SQLite. Three Opus review rounds; every finding is fixed.

Separate old bug, not fixed: a first PATCH of the monitoring config without email_recipients, before any settings row exists, sends the default list to the database unencoded. SQLite answers 500; PostgreSQL stores {} which is later read as a recipient.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Claims endpoints and review notifications work on PostgreSQL. One helper in claims_notifications.py converts dates and datetimes to ISO 8601 text; the monitoring, alert, link, metrics, dashboard and single-review paths use it, and the duplicate notification normalizer that broke the review webhook is gone. SQLite output is unchanged.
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
