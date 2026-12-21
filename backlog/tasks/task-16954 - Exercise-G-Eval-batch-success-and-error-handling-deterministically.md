---
id: TASK-16954
title: Exercise G-Eval batch success and error handling deterministically
status: Done
labels:
- tests
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The batch endpoint expects one evaluation type and flat inputs. A randomized nested fixture mixed item types and error policies and could stop before the result count assertion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Send three valid G-Eval items and check successful results and evaluation IDs.
- [x] #2 Verify the item order, counts and actual provider calls for a middle error with continuation on and off.
- [x] #3 Verify the failing seed on dev and with PR #4937 without changing production code.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. No new decision. This test preserves Docs/ADR/015-evaluations-existing-evaluator-integration.md and exercises the mounted route with only the judge provider mocked. Reproduced the one-result failure on dev and PR #4937 at seed 940803832. Plan: replace the randomized payload, inject the middle error at the provider boundary, then run both suites and static checks.
At seed 940803832 all six batch cases passed. All 28 endpoint and task checks passed on dev. Applying only the fixture diff to the PR #4937 integration passed 127 checks at that seed. The judge rejects the second request with HTTP 400 to avoid retries. Assertions verify provider inputs and calls, status and ID order, total items and success and failure counts. Bandit, Ruff and shard and ID checks passed. No production code or new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replace a randomized nested request with three valid flat G-Eval items. Check normal completion and both serial error policies with an offline judge. The unchanged API now has reproducible coverage for the original failure.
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
