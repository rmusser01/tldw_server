---
id: TASK-17796
title: Make the admin usage page tests wait for their panel data
status: Done
labels:
- tests
- ci
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Release PR #5884 failed frontend-required once because an admin usage page test read the status numbers as soon as the page heading appeared. The numbers arrive with a separate request. Seven more tests in the same file read tab data without waiting for it. Product behavior is correct.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every usage page test except the token filter test, which PR #5973 fixes, passes when all analytics replies arrive late but within the findBy wait
- [x] #2 No product code or test time limit changes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no, test-only change. CI run 51466272769 failed with 'Unable to find an element with the text: Providers available: 3 • Online: 2'. With every analytics reply delayed 1.5 s and a 10 s findBy wait in a scratch copy, 9 of 14 tests in the old file failed, one with the CI error. With this change only the token filter test fails, and all 14 pass once its fix from PR #5973 is added. An independent review got the same result with 350 ms replies and the default 1 s findBy wait. The real file passes 14 of 14; ESLint and tsc are clean. Local runs used a 60 s test limit because the loaded Mac exceeds the default 5 s in two tests that load many replies; the repository limit is unchanged. The review's findings are applied: the access and network tests wait for a loaded row, and the metadata failure test now checks loaded numbers instead of only a static heading. Bandit: not applicable, no Python changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Eight usage page tests now wait for a value from the reply before reading panel data, and the metadata failure test checks loaded numbers.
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
