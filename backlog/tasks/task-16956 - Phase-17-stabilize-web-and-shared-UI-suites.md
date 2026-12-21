---
id: TASK-16956
title: Phase 17 stabilize web and shared UI suites
status: In Progress
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify pinned frontend regressions and repair confirmed issues and warnings without editing installed dependencies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Classify test diagnostics and verify scoped fixes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR needed. Continue the Phase 17 suite plan under TASK-16954.
Use the locked Bun installation in the isolated copy. Confirm loopback tests and cross-project fixtures separately.
Locked full web unit run with repository fixtures and extended Testing Library wait in the temporary harness passed 2860, 14 skipped. 59 WebLayout tests passed without layout warnings after DOM assertions replaced static renders. Fixes include media redirect title, updated React/Dexie mocks, collection environment assertions and Ant Design API updates. Shared UI suite in progress.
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
