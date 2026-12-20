---
id: TASK-16936
title: Phase 5 storage review for 252 residual names
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Trace managed references, MCP bindings and worker tenant ownership from TASK-16935. Fix confirmed isolation gaps and record residual scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reconcile the 252 table names and document evidence
- [ ] #2 Regression test and fix confirmed scope mismatches
- [ ] #3 Verify touched paths and report follow-up
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve existing owner and tenant rules. Docs/ADR/086-authoritative-provider-credential-scope.md is related proposed guidance only. Plan IMPLEMENTATION_PLAN_phase5_storage.md.
MCP and managed references now verify owner ancestry, backend and grant state. Binding, status and scope runs passed 26 tests including legitimate team inheritance and mismatched organization denial. Two earlier runs saw a stale module import during teardown while scheduler code was being edited. Clean-process rerun passed. Bandit and Ruff comparison against 163650f7fbf found no added issues.
Research resume uses approving user and tenant during claim and recheck. 10 research checks passed, plus 31 scheduled execution and restricted PostgreSQL checks. Recurring question jobs now require persisted owner agreement and the matching run parent. 27 recurring job, owner and credential tests passed. 19 additional overlapping scheduled-task and backend cases passed.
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
