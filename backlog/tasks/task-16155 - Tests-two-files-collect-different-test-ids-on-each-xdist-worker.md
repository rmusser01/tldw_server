---
id: TASK-16155
title: 'Tests: two files collect different test ids on each xdist worker'
status: To Do
created_date: 2026-12-10 15:39
labels:
- claims
- tests
- bug
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while running TASK-13950.222 PR L2's suites. tests/Claims/test_claims_cluster_rebuild_jobs_worker.py parametrizes on uuid4(), and tests/Claims_Extraction/test_falsification.py parametrizes on a set of enums (order depends on PYTHONHASHSEED). Under -n 2, xdist aborts with 'Different tests were collected between gw0 and gw1' unless PYTHONHASHSEED is fixed and the uuid file runs serially.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both files produce the same ids on every worker with a random PYTHONHASHSEED
- [ ] #2 Both run under -n 2 with no special handling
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
