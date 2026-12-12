---
id: TASK-16346
title: Implement Watchlists creation UX review remediation
status: In Progress
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply TASK-16345 review, direction B with safety fixes first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Protect manual output scope, audience, repeatability and access
- [ ] #2 Improve briefing, alert and report creation and recovery
- [ ] #3 Track and verify remaining cross-workflow and strategic findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan and acceptance criteria: Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md. ADR required: no for client corrections within existing contracts. ADR-003 governs execution, ADR-109 and ADR-116 proposed context. Reassess durable changes.
Review sections 16–20 approved as design and acceptance criteria. Temporary plan IMPLEMENTATION_PLAN_watchlists_16346.md. Stages: 1 safety and reflow, 2 creation editors, 3 handoffs and effective scope, 4 regression and evidence.
Backend safeguards now reject missing explicit article IDs and clear linked schedules in manual mode. Preview and execution inherit null inclusion policy. Added read-only alert preview and notification-only snooze. Verified 12 report/policy, 4 scheduler and 15 content-alert API and pipeline tests. Bandit clean (test assertions excluded only for tests). OpenAPI regenerated from isolated HEAD plus these changes, including four paths already present in HEAD but absent from its fingerprint. ADR-069 governs contract generation. No architecture change.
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
