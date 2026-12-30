---
id: TASK-18669
title: 'Consolidate 5 conflicting Scheduler, ACP and Workflows Scheduler PRs (#5737,
  #5601, #5478, #5024, #5028)'
status: In Progress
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
- [ ] #1 All 5 conflicting Scheduler/ACP/Workflows PRs cleanly consolidated onto origin/dev with TASK-16936 tenant/owner CAS guards preserved
- [ ] #2 Static ratchets (guard, ruff, mypy, static_lint_suite, Bandit, OpenAPI, backlog format) pass with zero new findings
- [ ] #3 Targeted Workflows, ACP, Collections, DB_Management, and AuthNZ pytest suites pass
- [ ] #4 Pre-push code review passes with all Critical and Important findings resolved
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
