---
id: TASK-16562
title: Exercise Collections schema failures in email logging tests
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two privacy regressions stop before reaching injected database failures because a mock bypasses Collections initialization.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise the real Collections schema boundary with failing backends and no runtime database.
- [x] #2 Retain exception identity, cause, safe diagnostic and caller privacy checks and verify the email suite.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reviewed Docs/ADR/README.md and the scope of ADR-158. Only test construction changes. Plan: 1. Confirm both failures on dev. 2. Construct real Collections instances without initial schema creation. 3. Verify email diagnostics in isolation and with the archive changes.
Reproduced both AttributeErrors on dev at 84fb04e01d4 with 55 other tests passing. Constructed CollectionsDatabase with an injected backend and deferred schema setup. The same tests now reach ValueError and the chained SQLite OperationalError. All 187 email and task checks passed, as did all 195 email checks in the combined #4978 and #5677 trial. Ruff passed. The mypy ratchet reported no scoped files. Bandit found no new non-assert issues. No production or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use real Collections schema methods in the two email privacy tests. Verify the original cause and exception identity while keeping caller data out of diagnostics.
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
