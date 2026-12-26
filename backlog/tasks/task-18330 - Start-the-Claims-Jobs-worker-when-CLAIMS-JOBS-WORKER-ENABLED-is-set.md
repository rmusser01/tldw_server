---
id: TASK-18330
title: Start the Claims Jobs worker when CLAIMS_JOBS_WORKER_ENABLED is set
status: In Progress
labels:
- claims
- jobs
- config
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CLAIMS_JOBS_WORKER_ENABLED=true in the environment or in config.txt does not start the Claims Jobs worker in the server, while CLAIMS_JOBS_ENABLED=true does make the API queue jobs. Accepted rebuild jobs then stay queued forever. The worker's lifecycle predicate reads the loaded settings, and the settings loader never resolves this key.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 CLAIMS_JOBS_WORKER_ENABLED=true in the environment enables the worker with the settings the server loads
- [x] #2 The same key in the ClaimsMonitoring section of config.txt works too, and the environment wins over the file
- [x] #3 The worker stays off by default
- [x] #4 A live server started with CLAIMS_JOBS_ENABLED and CLAIMS_JOBS_WORKER_ENABLED completes a claims rebuild job without a separate worker process
- [x] #5 The operator documentation matches the behaviour
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. It restores the documented meaning of an existing setting; worker ownership, defaults and routing are unchanged. The settings loader now resolves CLAIMS_JOBS_WORKER_ENABLED next to CLAIMS_JOBS_ENABLED (environment, then [ClaimsMonitoring], then false). The resolver golden gained only this key; everything else in it is identical. Live check on SQLite with both variables set: on dev the rebuild job stays queued; with the fix it completes in the server process. The runbooks already described this behaviour, so they needed no edit.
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
