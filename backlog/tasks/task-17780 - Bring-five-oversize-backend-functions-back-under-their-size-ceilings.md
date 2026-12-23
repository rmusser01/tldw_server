---
id: TASK-17780
title: Bring five oversize backend functions back under their size ceilings
status: In Progress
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
- [ ] #1 All five functions are at or under their existing line and parameter ceilings
- [ ] #2 function_size_baseline.json is unchanged
- [ ] #3 Public signatures of JobManager.create_job, HttpxAdapter.request and fetch are unchanged
- [ ] #4 The affected Jobs, HTTP client, config and character import tests give the same results as on dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Internal refactor with no change to behaviour, storage, public API or ownership boundaries. The remaining oversize functions are covered by PRs 5970 and 5939.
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
