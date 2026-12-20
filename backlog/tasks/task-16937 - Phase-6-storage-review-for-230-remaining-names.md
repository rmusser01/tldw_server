---
id: TASK-16937
title: Phase 6 storage review for 230 remaining names
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow TASK-16936 with caller review of 30 tables especially evaluation data, moderation, MCP approvals and feedback. Repair confirmed isolation gaps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account for all 230 names and trace 30 priority entries
- [x] #2 Test and repair confirmed isolation failures
- [ ] #3 Record verification and residual risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Enforce existing ownership boundaries, retaining Docs/ADR/013-evaluations-deletion-lifecycle.md and Docs/ADR/120-backend-aware-evaluations-persistence.md. Plan IMPLEMENTATION_PLAN_phase6_storage.md.
Plan IMPLEMENTATION_PLAN_phase6_storage.md. ADR assessment: ADR-013 and ADR-120 govern evaluation lifecycle and persistence. Existing ownership contracts, no new durable decision.
Caller review of 30 entries and static triage of 200. Initial tests reproduced result and preset replacement, approval scope leakage and moderation replay. The PostgreSQL approval test first found an ambiguous parameter in policy creation. Switched policy and decision readback to inserted identity. Final focused runs passed 68 related checks, 20 evaluations and moderation checks, 2 approval repository cases on PostgreSQL and SQLite, and 21 approval and register checks. Bandit non-assert baseline 24 unchanged and Ruff 14 to 13.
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
