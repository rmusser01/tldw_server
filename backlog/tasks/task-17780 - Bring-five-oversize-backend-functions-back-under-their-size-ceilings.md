---
id: TASK-17780
title: Bring five oversize backend functions back under their size ceilings
status: Done
labels:
- backend
- tests
- refactor
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_functions_stay_under_their_ceilings fails on dev. Five of the functions have no open PR: load_chat_history_from_file_and_save_to_db, JobManager.admit_job, load_settings, _fetch_httpx_response and fetch. Move self-contained lines into helpers without changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All five functions are at or under their existing line and parameter ceilings
- [x] #2 function_size_baseline.json is unchanged
- [x] #3 Public signatures of JobManager.create_job, HttpxAdapter.request and fetch are unchanged
- [x] #4 The affected Jobs, HTTP client, config and character import tests give the same results as on dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Internal refactor with no change to behaviour, storage, public API or ownership boundaries. The remaining oversize functions are covered by PRs 5970 and 5939.
Verification (local, macOS, PostgreSQL 18). HTTP client, config, web scraping, research and lint: 3,129 passed, 4 failed, 16 skipped. Jobs default run: 2,698 passed, 6 failed, 1,742 skipped. Jobs gated run (RUN_JOBS=1, -m 'jobs or pg_jobs'): 1,735 passed, 4 failed, 3 skipped. Webhooks, characters, claims, media and database: 1,114 passed, 8 failed. All 22 failures were compared with clean dev at f68165824d8: 16 fail the same way there, 2 are intermittent on both sides, and 4 failed once under heavy load and then passed on both sides. Ruff and mypy ratchets: 0 new findings. Bandit: 1 finding before and after, the same one.
Code review: two passes by Claude Fable, no defect found in the production code. The second pass found that the tightened request-metric test depended on test order; it now registers the metric itself and expects exactly one more request. No user documentation is affected.
Known blocker: the size ratchet stays red until PR 5970 (dispatch_run, WatchlistsDatabase.ensure_schema) and PR 5939 (_serve_voice_socket, process_and_store_content, _handle_job) merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The five functions are at or under their existing ceilings and function_size_baseline.json is unchanged: load_chat_history_from_file_and_save_to_db 366 to 307 lines, admit_job 370 to 337 (21 to 20 parameters), load_settings 1355 to 1344, _fetch_httpx_response 354 to 336 (19 to 18 parameters), fetch 408 to 380. Self-contained helpers moved to module level, the job command is built once with dataclasses.replace, the two admission exemptions became JobAdmissionExemptions, and success metrics moved to _record_http_success. No behaviour or public signature changed.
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
