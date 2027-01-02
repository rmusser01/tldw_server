---
id: TASK-18330
title: Start the Claims Jobs worker when CLAIMS_JOBS_WORKER_ENABLED is set
status: Done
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
ADR required: no. It restores the documented meaning of an existing setting; worker ownership, defaults and routing are unchanged.

The settings loader now resolves CLAIMS_JOBS_WORKER_ENABLED next to CLAIMS_JOBS_ENABLED (environment, then [ClaimsMonitoring], then false). The resolver golden gained only this key; everything else in it is identical. The rebuild runbook and Env_Vars.md already described this behaviour. Claims_Monitoring_Implementation.md counted seven file settings; it now names the worker flag instead.

Upgrade effect: an install that already sets both flags runs its queued Claims jobs, old alert deliveries included, at the next start. The changelog says so.

Verification (Python 3.12, macOS): the new test failed for the environment and config-file cases before the fix. After it: claims jobs, startup and lifecycle worker suites 867 passed, 15 skipped (PostgreSQL not reachable); tests/Config 812 passed, 1 failed on a Hypothesis too-slow health check in test_module_yaml_integration.py that also fails on unmodified dev under load and passes alone on this branch; static lint suite 117 passed; pre-commit passed; Bandit has no findings in config.py. Live on SQLite with both variables set: on dev the rebuild job stays queued, with the fix it completes in the server process and the worker stops cleanly; with no flags set the worker does not start. An Opus review found no code defects; its changelog, documentation and task findings are fixed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
CLAIMS_JOBS_WORKER_ENABLED now reaches the server's settings from the environment and config.txt, so the Claims Jobs worker starts and queued jobs run. The default stays off.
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
