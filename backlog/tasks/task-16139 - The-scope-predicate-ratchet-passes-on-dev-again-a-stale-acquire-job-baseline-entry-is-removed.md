---
id: TASK-16139
title: 'The scope-predicate ratchet passes on dev again: a stale acquire_job baseline
  entry is removed'
status: Done
labels:
- ci
- lint
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
tests/lint/test_scope_predicate_ratchet.py failed on dev since eb24342c89 (Enforce scoped Jobs claim quotas after PostgreSQL lock waits). That commit replaced 'if command.max_inflight_quota and command.owner_user_id:' in Jobs/operations/postgres/lifecycle.py::acquire_job with 'quota_owner = command.owner_user_id if command.max_inflight_quota else None' (same behaviour: the quota lock is per owner) but left the entry in Helper_Scripts/ci/scope_predicate_baseline.txt, so the ratchet's stale-entry check failed. backend-required skips that step for PRs to dev, so it would have failed the next release PR to main.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Helper_Scripts/ci/scope_predicate_baseline.txt no longer lists postgres/lifecycle.py::acquire_job, and tests/lint/test_scope_predicate_ratchet.py passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Run: tests/lint/test_scope_predicate_ratchet.py failed on dev (1 failed, 16 passed: the stale entry) and passes with the entry removed (17 passed). No code changes; Bandit not applicable (baseline text file only). Known skips: none.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Removed the stale postgres/lifecycle.py::acquire_job entry from the scope-predicate baseline; eb24342c89 had rewritten that predicate into a form the ratchet does not match. The ratchet passes again, so the next release PR to main will not fail on it.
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
