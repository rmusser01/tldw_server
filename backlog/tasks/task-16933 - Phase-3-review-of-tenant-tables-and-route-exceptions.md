---
id: TASK-16933
title: Phase 3 review of tenant tables and route exceptions
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the Phase 2 baseline of 343 owner-bearing table names and 130 route entries. Fix confirmed gaps and document intentional and unresolved cases.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Account for every original table and route with source evidence and disposition
- [ ] #2 Test and enforce confirmed ownership and access controls
- [ ] #3 Verify baseline checks and record deploy steps and residual risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply Docs/ADR/018-resource-governance-endpoint-policy-and-route-map.md and existing owner-scoped database architecture. Related TASK-13950.134 and TASK-13950.65. Plan IMPLEMENTATION_PLAN_phase3_scope_review.md.
Linked the 343 names to DDL and the 130 original exceptions to mounted FastAPI handlers. Validate study data with the repository restricted PostgreSQL role. Separate intentional capabilities and unverified stores from proven enforcement.
Protected MCP catalog connection tests with the catalog authentication dependency. Setup writes require administrator credentials in production and explicit proxy trust for forwarded local bootstrap. Five regression checks failed before the changes. All 37 focused setup and MCP checks passed afterwards.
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
