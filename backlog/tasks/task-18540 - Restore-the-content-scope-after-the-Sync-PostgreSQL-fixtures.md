---
id: TASK-18540
title: Restore the content scope after the Sync PostgreSQL fixtures
status: Done
labels:
- tests
- sync
- postgres
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The library fixture (test_research_chat_exchange.py) and the backend fixture (test_research_source_exchange.py) enter user 101's content scope before requesting migrated_runtime, which enters its own. pytest tears the requesting fixture down first, so the two resets run out of order and user 101 stays set for the rest of the process. Nine later VectorStores and AuthNZ_Unit tests then fail although each passes alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both fixtures request migrated_runtime before entering their own scope
- [x] #2 migrated_runtime fails at teardown when another fixture's scope is reset out of order
- [x] #3 The five-file run with PostgreSQL and -p no:randomly passes
- [x] #4 Every test file that uses migrated_runtime passes with the teardown check
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test fixtures only; no runtime, schema or policy change.
Private PostgreSQL 18, pytest -p no:randomly. Five-file run: 9 failed / 67 passed before, 76 passed after. The teardown check alone, without the fix, failed all 6 leaking PostgreSQL cases in test_research_chat_details.py and test_research_source_exchange.py.
All other migrated_runtime users, each group followed by test_authenticated_content_scope.py: 78, 121, 26 and 135 passed; the last group had 205 passed and 1 failed. That failure (test_conflicting_released_v98_databases_preserve_pins_and_receipts[dev]) came from the private server running on Pacific time; the file passes 29/29 with the server on UTC.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
library and backend now request migrated_runtime before entering their own content scope, so the resets run in the right order. migrated_runtime checks at teardown that its own scope is still active, so the same mistake fails where it is made.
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
