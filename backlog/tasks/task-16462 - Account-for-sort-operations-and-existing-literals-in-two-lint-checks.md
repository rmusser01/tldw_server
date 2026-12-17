---
id: TASK-16462
title: Account for sort operations and existing literals in two lint checks
status: Done
labels:
- ci
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three lint failures reproduce independently on dev and on a combined tree including #5269 and #5343. Record the exact keyword count and test-marker locations without changing production or the scan logic.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Document the two sort expressions and the existing SQL function and admin test marker at their precise locations.
- [x] #2 Run both suites on the repair and with the two affected drafts. Confirm new violations and removed cases remain detectable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce on dev, compare the flagged source locations, update the documented baselines only and exercise both positive and negative controls. ADR required: no. No runtime, tooling, or static policy change. The requester approved a standalone test-only PR and waived only its human summary after verification.
Confirmed the three failures in a separate dev baseline with 32 passing tests. Inspected the AST matches, query token and existing explicit admin marker. Keep scanning logic unchanged.
Both lint suites passed all 35 tests on the repair and again with #5269 and #5343. Eight controls on each tree verified detection of added violations and stale allowances. Scoped Ruff passed. Bandit reported only 24 existing test assertions. No cases skipped.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Documented two keyword ordering operations, the SQL GREATEST function and the existing admin test marker in their respective baselines. Production behavior and detection logic are unchanged.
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
