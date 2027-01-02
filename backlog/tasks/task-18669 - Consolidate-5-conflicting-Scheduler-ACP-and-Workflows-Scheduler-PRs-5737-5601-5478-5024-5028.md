---
id: TASK-18669
title: 'Consolidate 5 conflicting Scheduler, ACP and Workflows Scheduler PRs (#5737,
  #5601, #5478, #5024, #5028)'
status: Done
labels:
- scheduler
- acp
- workflows
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 4 high-priority rollup consolidating five conflicting PRs sharing workflows_scheduler.py, Workflows_Scheduler_DB.py, acp_schedules.py, and scheduler_workflows.py: #5024 (recurring skip mode lifetime), #5478 (zero misfire grace), #5028 (unusable recurring workflow target rejection), #5601 (owner-scoped schedule reads/writes), and #5737 (ACP runner controls on immediate, scheduled, and triggered runs). ADR required: no — consolidation rollup of already-scoped scheduler/ACP fixes preserving existing contracts and TASK-16936 tenant/owner fences.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 5 conflicting Scheduler/ACP/Workflows PRs cleanly consolidated onto origin/dev with TASK-16936 tenant/owner CAS guards preserved
- [x] #2 Static ratchets (guard, ruff, mypy, static_lint_suite, Bandit, OpenAPI, backlog format) pass with zero new findings
- [x] #3 Targeted Workflows, ACP, Collections, DB_Management, and AuthNZ pytest suites pass
- [x] #4 Pre-push code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Code review follow-up: handle concurrent deletion of previously-run schedule in RecurringSkip.claim (treat current is None as RecurringScheduleChanged instead of RecurringOverlap), add regression test, remove redundant local json imports in scheduler_workflows.py, sort imports in test_acp_run_controls.py. Verified: 60 passed (test_recurring_skip_lifetime, test_schedule_owner_reads, test_acp_run_controls), guard=0, ruff=36/0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 5 conflicting Scheduler/ACP/Workflows PRs (#5024, #5478, #5028, #5601, #5737) onto origin/dev while preserving TASK-16936 tenant/owner CAS guards. ADR required: no (rollup of already-scoped fixes preserving existing contracts). Fixed cross-PR integration seams (10fe348a6e5) and all Critical/Important pre-push code review findings C1-C2, I1-I3, M1, M4 (36dcf9875ff) with 4 new regression tests. Verified: guard OK, ruff 36/0, mypy 21/0, static_lint_suite 117/117, Bandit 0 findings, OpenAPI fingerprint+paths OK, backlog format ratchet 4/4, targeted 14-file pytest suite (393 collected, 0 failed) + post-review 9-file rerun (221 passed, 56 Postgres-skipped, 0 failed). Reviewer sign-off: Ready to push: Yes.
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
