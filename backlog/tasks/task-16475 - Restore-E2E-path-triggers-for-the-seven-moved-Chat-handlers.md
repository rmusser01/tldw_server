---
id: TASK-16475
title: Restore E2E path triggers for the seven moved Chat handlers
status: In Progress
labels:
- ci
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-15721 RAG gate checks reproduced a classifier regression on dev. The moved endpoint inventory for TASK-13950.214 includes seven Chat modules that no longer trigger end-to-end checks when changed alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every file in the existing moved endpoint inventory triggers E2E when changed alone.
- [x] #2 Keep the E2E scope limited to moved Chat modules and verify classifier and workflow contracts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Exposed by TASK-15721.2619 and TASK-15721.2620 verification. Reproduce the existing failing test, add exact paths following the adjacent entries, then run classifier and workflow contracts. ADR assessment reviewed Docs/ADR/README.md including proposed ADR-115. No ADR required because the existing gate policy and job topology stay unchanged.
Reproduced test_every_moved_endpoint_file_still_enables_e2e on c56e1e7fdd. Seven paths were absent. Added those exact entries in Helper_Scripts/ci/path_classifier.py. Comparing each of the 77 tracked Chat files individually changed only those seven E2E flags. The existing moved-file regression now passes. The classifier and license-first workflow contract suites passed all 342 tests with no skips. Ruff lint, scoped formatting and Bandit passed. Whole-file formatting would reflow two unrelated expressions outside this change.
Draft https://github.com/rmusser01/tldw_server/pull/5819 targets dev. The local pre-push gate passed. Repeated both contract suites after applying the CI changes from #5745 and #5767 together in a temporary Git index. All 342 passed.
Independent review of #5819 compared every classifier flag on all 77 tracked Chat paths with dev. Only the seven moved handlers changed, each enabling E2E. All 342 classifier and license workflow contract tests passed with no skips. Ruff lint and Bandit passed. Formatting differences are confined to two unchanged expressions. The existing moved-handler policy still applies and no user-facing documentation changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored the existing end-to-end trigger for seven Chat files moved from endpoints. Exact paths leave the rest of the Chat package and other CI flags unchanged.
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
