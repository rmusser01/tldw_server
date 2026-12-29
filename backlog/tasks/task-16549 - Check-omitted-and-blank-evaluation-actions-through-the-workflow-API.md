---
id: TASK-16549
title: Check omitted and blank evaluation actions through the workflow API
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The adapter contract changed in de5581bd42e. Exercise both forms through a saved workflow so the endpoint tests agree with its evaluation service.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An omitted action with a response selects G-Eval.
- [x] #2 An explicitly blank action returns missing_action and no evaluation ID.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment — No new decision. ADR-015 covers the existing evaluation service. Reproduce the stale assertion, verify both inputs through the API, then check the scheduler integration offline.
Reproduced the stale missing_action assertion on dev. The revised API and evaluation adapter suites passed 195 tests. The scheduler integration with #5020 and #5308 passed all 382. Test docstrings cover the two inputs. Test-only change. No runtime or API documentation changes, skips or known blockers. Bandit checked the test module before commit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Submit saved evaluation steps through the workflow API. Check that an omitted action selects simulated G-Eval and that a whitespace action returns missing_action without an evaluation ID.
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
