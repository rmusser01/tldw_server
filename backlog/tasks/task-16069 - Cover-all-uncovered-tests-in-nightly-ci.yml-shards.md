---
id: TASK-16069
title: Cover all uncovered tests in nightly ci.yml shards
status: Done
labels:
- ci
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add the 28 uncovered test files and align the Media and Writing shard definitions in .github/workflows/ci.yml so Helper_Scripts/ci/check_shard_coverage.py and test_required_workflow_contracts.py pass on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 check_shard_coverage.py exits 0 with 0 new uncovered test files
- [ ] #2 test_required_workflow_contracts.py passes 100%
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
