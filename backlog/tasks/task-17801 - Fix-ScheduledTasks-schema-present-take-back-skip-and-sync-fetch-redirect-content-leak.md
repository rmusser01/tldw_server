---
id: TASK-17801
title: Fix ScheduledTasks schema_present take-back skip and sync fetch redirect content
  leak
status: Done
labels:
- security
- bug
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediation for retroactive Carbon code-review Critical findings on PR #5541 (ScheduledTasksDatabase.schema_present requiring post-migration index breaks AuthNZ take_back_sweep.pause_scheduled_tasks on pre-migration DBs; write wrappers and control-plane ensure_schema_once) and PR #5520 (sync http_client._fetch_httpx_response bypassing _RedirectHop for content= leaks request bodies across 301/302/303 and cross-origin 307/308 redirects).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ScheduledTasksDatabase.schema_present reports table presence for pre-migration DBs while ensure_schema_once uses _schema_current; take_back_sweep pauses tasks on pre-migration DBs
- [x] #2 Sync http_client.fetch routes content through _RedirectHop so 301/302/303 strips content and cross-origin 307/308 refuses replay
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — bugfix restoring existing ScheduledTasksDatabase.schema_present() and sync http_client redirect body isolation contracts without architectural change. Verified: 225 passed across http_client/DB_Management/Notifications suites + 2 passed in test_take_back_sweep_sqlite.py (including new pre-migration DB test); _fetch_httpx_response=349/16 <= 349/18, fetch=407/2 <= 407/2.
Bandit (.venv/bin/python -m bandit -q on http_client.py, Scheduled_Tasks_DB.py, scheduled_tasks_control_plane_service.py): 0 findings. Fixed review findings: warm-memo ensure_schema_once() before DROP INDEX, singular scheduled_task in not_checked assertion, and _schema_current() in test_storage_schema_per_database.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed retroactive Carbon critical findings from #5541 (ScheduledTasksDatabase.schema_present() pre-migration take-back skip and missing _write() guards) and #5520 (sync http_client.fetch raw content= cross-origin redirect body leak and _fetch_httpx_response/fetch size ratchets).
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
