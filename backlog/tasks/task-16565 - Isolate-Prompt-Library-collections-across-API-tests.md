---
id: TASK-16565
title: Isolate Prompt Library collections across API tests
status: Done
labels:
- tests
- prompts
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A client that updates a collection and a later client expecting an empty list share the app salt, database path and cached connection. Give each test a separate database without changing production identity handling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The update case followed by the empty list case passes in the same pytest process.
- [x] #2 Cross-user lookup remains hidden and the original owner still reads the collection.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR required. ADR-147 and ADR-317 retain existing library behavior. Reproduced on dev 83d947c6ef3 and the combined #5222 and #5785 trial. Plan to isolate the API client fixture with a per-test salt, rerun both orders and the integration suite, and check task format and static regressions.
Verified the failing order and owner isolation in one process (3 passed). The Prompt Management integration and task checks passed all 591 cases. The combined #5222 and #5785 run passed all 239 cases with the same fixture. No skips. Ruff and Bandit found no new issues. The mypy ratchet has no scoped files. Test-only change with no public documentation impact.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared FastAPI app now gets a temporary Prompt Library salt for each test client fixture. Clients keep the same database through one test and pytest restores the previous state on teardown. Production code and user isolation checks are unchanged.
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
