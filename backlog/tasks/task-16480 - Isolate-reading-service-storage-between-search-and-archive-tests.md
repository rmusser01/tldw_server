---
id: TASK-16480
title: Isolate reading service storage between search and archive tests
status: In Progress
labels:
- testing
- reading
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The reading service tests reuse a database directory after deleting it. A punctuation search and archive save both exercise user 464. Running the search first makes the archive fail with storage_unavailable on dev and #5173.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two cases pass in the order that failed, without changing either test assertion or user ID.
- [x] #2 The full reading service suite passes with the original randomized seed and the archive tests continue to use real SQLite storage.
- [x] #3 Only the fixture and task record change.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan. Reproduce the ordered failure, give each service test a pytest temporary directory, then verify the ordered pair, full service suite and existing static checks. ADR assessment. No new decision. ADR-020 and ADR-318 remain unchanged because the fixture only isolates test roots.
Reproduced a passing search followed by a failing archive save for user 464 with dev and #5173. The archive case passed by itself. After isolating storage the ordered pair passed and all 29 reading service tests passed with seed 1439169619. The first full run hit a Hypothesis input-generation health check on an unrelated property, then passed unchanged. Both Ruff versions passed. The mypy ratchet had no scoped app edits. Bandit reported only existing test assertions. No production documentation changes are needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use a pytest temporary directory for each test in the reading service suite so repeated user IDs cannot reuse a path whose files were removed by the preceding case. All existing test cases, IDs and assertions remain unchanged.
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
