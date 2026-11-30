---
id: TASK-15887
title: Fix tests that fail on dev after the November 29 merges
status: In Progress
labels:
- tests
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 1903bb11d9 the function-size and endpoint-patch ratchets and the test-quality ratchet fail on code merged on November 29 (TASK-15801, TASK-15873, the media trash search). The full regression run on dev may find more.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The function-size, endpoint-patch and test-quality ratchets pass on dev
- [ ] #2 Failures found by the full regression run on dev are fixed or recorded with a reason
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
