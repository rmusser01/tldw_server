---
id: TASK-17747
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
Settings navigation diagnostics: initial suite missed controls or held a detached editor. Live queries fixed stale nodes. A controlled animation frame reproduced a separate selection-focus race. The targeted regression passes with a containment check. A temporary trace showed the intermediate route could consume focus that belonged to the returning definition. Scoped the focus handoff and waited for actual navigation confirmation. Last subset 14 passed, one declined Forward traversal still intermittent (focus on body). Reassess separately without weakening focus assertions.
Migrated Ant Design modal mask and Dropdown lifecycle options. Related 10-file run passed 947 cases, with six failures in Playground and Settings. Playground passed with a local 60s test ceiling. Restored the Quiz and Prompt Sync fixtures in the isolated install. Remaining Ant Design Drawer warnings include two files with large pre-existing user edits, left intact.
The 94-case Settings rerun passed every focus and navigation case. The one English metadata wait failure passed in isolation. All three restored-fixture suites passed. Updated StudioPane to assert on the actual Ant Design confirmation scroll region, all 41 tests passed. First shared UI retry had 33 residual failures, including 26 explicit per-test timeouts, on this busy host.
Renumbered from TASK-16956 when dev was merged on 2026-12-22, because dev had taken that number. Commits made before the merge cite TASK-16956.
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
