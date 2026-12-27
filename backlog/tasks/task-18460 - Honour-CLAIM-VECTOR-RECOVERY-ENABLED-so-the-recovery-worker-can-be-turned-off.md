---
id: TASK-18460
title: Honour CLAIM_VECTOR_RECOVERY_ENABLED so the recovery worker can be turned off
status: Done
labels:
- claims
- config
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CLAIM_VECTOR_RECOVERY_ENABLED=false in the environment or in config.txt does not stop the claim vector recovery worker. Its lifecycle predicate reads the loaded settings, and the settings loader never resolves this key, the same gap as TASK-18330. The setting is also undocumented.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 CLAIM_VECTOR_RECOVERY_ENABLED=false in the environment keeps the worker from starting with the settings the server loads
- [x] #2 The same key in the ClaimsMonitoring section of config.txt works too, and the environment wins over the file
- [x] #3 When the key is unset or blank the worker stays on, and stays off in test mode
- [x] #4 A live server started with the flag set to false does not start the worker, and one without it does
- [x] #5 The setting and the effect of turning it off are documented
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-132 keeps recovery on by default and independent of Jobs; this only makes the existing opt-out work.

The settings loader now carries CLAIM_VECTOR_RECOVERY_ENABLED (environment, then [ClaimsMonitoring]). It has no loader default and is passed on unconverted, because the worker treats unset and blank as 'use my default': on, and off in test mode. A blank environment value hides the file, as for every key in this loader. The resolver golden gained only this key.

With the worker off, edits still try to update their vectors at once; one that fails stays pending, and embedding-based claim clustering leaves that claim out. Claim search reads the SQL text and is not affected.

Verification (Python 3.12, macOS): the new test failed for the environment, config-file and test-mode opt-in cases before the fix. Live on SQLite with the flag set to false: the worker runs before the fix and not after it; with the flag unset it still runs. Claims worker, vector, startup and lifecycle suites: 1584 passed, 36 skipped, 4 failed. tests/Config and tests/lint: 1438 passed, 1 skipped, 25 failed. All 29 failures also occur on the unmodified base commit 8051fbe2306 in the same order. pre-commit and the mypy ratchet pass; Bandit has no findings in config.py. An Opus review found no code defects; its documentation, test and task findings are fixed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
CLAIM_VECTOR_RECOVERY_ENABLED now reaches the server's settings from the environment and config.txt, so setting it to false keeps the claim vector recovery worker from starting. The default stays on.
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
