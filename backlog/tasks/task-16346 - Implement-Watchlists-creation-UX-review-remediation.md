---
id: TASK-16346
title: Implement Watchlists creation UX review remediation
status: Done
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
- [x] #1 Protect manual output scope, audience, repeatability and access
- [x] #2 Improve briefing, alert and report creation and recovery
- [x] #3 Track and verify remaining cross-workflow and strategic findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan and acceptance criteria: Docs/Reviews/WATCHLISTS_CREATION_UX_HCI_REVIEW_2026_12_11.md. ADR required: no for client corrections within existing contracts. ADR-003 governs execution, ADR-109 and ADR-116 proposed context. Reassess durable changes.
Review sections 16–20 approved as design and acceptance criteria. Temporary plan IMPLEMENTATION_PLAN_watchlists_16346.md. Stages: 1 safety and reflow, 2 creation editors, 3 handoffs and effective scope, 4 regression and evidence.
Backend safeguards now reject missing explicit article IDs and clear linked schedules in manual mode. Preview and execution inherit null inclusion policy. Added read-only alert preview and notification-only snooze. Verified 12 report/policy, 4 scheduler and 15 content-alert API and pipeline tests. Bandit clean (test assertions excluded only for tests). OpenAPI regenerated from isolated HEAD plus these changes, including four paths already present in HEAD but absent from its fingerprint. ADR-069 governs contract generation. No architecture change.
Implementation record and remaining design scope: Docs/Design/2026-12-11-watchlists-creation-remediation.md. Backend 08a13e6427. Focused tests passed across reruns (267 monitor/setup, 225 reports/updates, 59 shell/store, 17 alert editor, locale checks, source usage and deletion). Initial contract failures for missing locale copy corrected and rerun. Chromium passed 8/8 Watchlists demo and reader cases with local fixtures. Targeted TS check clean. ESLint zero production errors, six existing warnings. Ruff has existing diagnostics, compared with HEAD before backend commit, none new. No live provider or outbound tests. Native translation review and strategic gaps including durable drafts, notification history and cross-run composition remain.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shipped targeted changes across F01–F21 for private reports, exact scope, alert trials and snooze, manual monitoring, keyboard and responsive behavior. Follow-up scope is documented per finding. Backend and UI committed separately.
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
