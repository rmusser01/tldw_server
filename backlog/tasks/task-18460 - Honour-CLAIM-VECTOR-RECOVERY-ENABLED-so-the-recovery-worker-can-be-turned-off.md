---
id: TASK-18460
title: Honour CLAIM_VECTOR_RECOVERY_ENABLED so the recovery worker can be turned off
status: In Progress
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
- [ ] #1 CLAIM_VECTOR_RECOVERY_ENABLED=false in the environment keeps the worker from starting with the settings the server loads
- [ ] #2 The same key in the ClaimsMonitoring section of config.txt works too, and the environment wins over the file
- [ ] #3 When the key is unset or blank the worker stays on, and stays off in test mode
- [ ] #4 A live server started with the flag set to false does not start the worker, and one without it does
- [ ] #5 The setting and the effect of turning it off are documented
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
