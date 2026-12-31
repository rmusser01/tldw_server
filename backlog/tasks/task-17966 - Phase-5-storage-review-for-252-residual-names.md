---
id: TASK-17966
title: Phase 5 storage review for 252 residual names
status: Done
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Trace managed references, MCP bindings and worker tenant ownership from TASK-17965. Fix confirmed isolation gaps and record residual scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile the 252 table names and document evidence
- [x] #2 Regression test and fix confirmed scope mismatches
- [x] #3 Verify touched paths and report follow-up
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve existing owner and tenant rules. Docs/ADR/086-authoritative-provider-credential-scope.md is related proposed guidance only. Plan IMPLEMENTATION_PLAN_phase5_storage.md.
MCP and managed references now verify owner ancestry, backend and grant state. Binding, status and scope runs passed 26 tests including legitimate team inheritance and mismatched organization denial. Two earlier runs saw a stale module import during teardown while scheduler code was being edited. Clean-process rerun passed. Bandit and Ruff comparison against 163650f7fbf found no added issues.
Research resume uses approving user and tenant during claim and recheck. 10 research checks passed, plus 31 scheduled execution and restricted PostgreSQL checks. Recurring question jobs now require persisted owner agreement and the matching run parent. 27 recurring job, owner and credential tests passed. 19 additional overlapping scheduled-task and backend cases passed.
Phase 5 register covers 252 names and 2,769 matches in 184 app files. The 22 priority entries include 6 changed, 10 existing controls tested, 4 parent checks and 2 privileged surfaces. Remaining static review covers 173 other and 57 SQLite entries. All 26 historical register and RLS CI tests passed. The standalone guard reports 278 baseline names plus 28 dynamic declarations. No policy exemptions added.
The 75 scheduler and contract cases passed across runs. Two initial fixture failures (history scope argument and named SQLite rows) were corrected and both included in a green 26-case rerun. In total 195 distinct focused tests passed excluding repeated cases. Full suite and deployed data were not checked. Compilation, diff checks, RLS ratchet and links passed. Bandit 9 non-assert findings before and after, Ruff 54 to 32, neither with new issues. Docs/Operations/Phase_5_access_review.md and phase5_table_review.csv document next checks. Completed temporary plan removed per AGENTS.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed all 252 names. Enforced MCP ownership and local backend identity. Bound workflow schedules, research resumes and recurring question jobs to verified identity. Further caller and deployment review remains for 230 statically assessed names. Drain older workers and review legacy rows before deployment.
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
