---
id: TASK-18006
title: Endpoints that catch database errors themselves answer 503 when no PostgreSQL
  connection was available
status: Done
labels:
- api
- database
dependencies:
- TASK-17985
updated_date: 2026-12-26 12:02
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-17985 added one app-level 503 database_unavailable answer for ConnectionUnavailableError, but endpoints with their own except clause turn the outage into their own 500 or 400 before that handler sees it. Let the outage through in every endpoint handler that can really catch it, and keep all other responses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An endpoint whose own except clause can catch ConnectionUnavailableError answers 503 database_unavailable instead of its own 500 or 400
- [x] #2 Other database errors keep their current status and detail
- [x] #3 No response contains driver text
- [x] #4 File and row cleanup that ran before the 500 still runs before the 503
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. It reuses the 503 handler, mapper and wrapper_type from TASK-17920 and TASK-17985.
Tests: tests/Services/test_endpoint_connection_unavailable.py, 175 cases. Unfixed base: 90 failed, 85 passed. Fixed: 175 passed.
On real PostgreSQL, failing every pool checkout of 40 Media and data-table request types in turn gave 56 answers of 500 before and none after.
Left alone on purpose: watchlists retry_run_audio (the audio job is already submitted, a 503 invites a second paid one), ingest_web_content and process_web_scraping (the crawl already ran), navigation fallbacks.
Follow-up: handlers that catch only CharactersRAGDBError need the mapper.
The 562 existing test files that touch this code were run on the merged code. 14 files still fail, and also fail on PR 6053's commit without this change; the PR lists each cause.
Both 503 test files were in no CI shard, so the full suite would have skipped them. One glob in full_suite_shards.yml now covers both.
test_configured_store_outages.py now expects 503 during an outage. Its last line still fails, as on dev, until PR 5969 (TASK-17032) fixes GET /watchlists/sources on PostgreSQL.
Not run: the full test suite.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Endpoints that catch database errors themselves now answer 503 database_unavailable when no PostgreSQL connection was available. Other database errors keep their status and detail, and cleanup still runs first.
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
