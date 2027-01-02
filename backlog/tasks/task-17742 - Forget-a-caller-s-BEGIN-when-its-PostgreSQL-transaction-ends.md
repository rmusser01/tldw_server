---
id: TASK-17742
title: Forget a caller's BEGIN when its PostgreSQL transaction ends
status: Done
labels:
- database
dependencies:
- TASK-17739
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of TASK-17739. PostgreSQLBackend._begun remembered the connections on which a caller sent BEGIN. Only disconnect() and the next statement through the backend cleared a mark, so it could outlive its transaction: after BEGIN, commit() and a read on the driver's own cursor, a write through savepoint_transaction() was lost again. A connection that went back to the pool also kept its mark, and a new connection could get the same id().
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A connection that is returned to the pool or discarded no longer counts as begun by a caller.
- [x] #2 A test returns a connection after BEGIN, borrows it again, reads with the driver's own cursor and then saves a write through savepoint_transaction().
- [x] #3 The mark ends with the transaction, however it ends: commit or rollback on a wrapper or on the driver, or a COMMIT in the same string as the BEGIN.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Done together with TASK-17739 after its review. The set of marked connections is gone. After a caller's BEGIN the backend runs SET LOCAL app.caller_began = 'on', and PostgreSQL drops that setting when the transaction ends. The helper reads it in the same query that asks for the transaction ID.

Tests: test_a_finished_begin_does_not_claim_a_later_read, five ways to end the transaction with both helpers. Eight of the ten cases failed before the change. The two that return the connection to the pool passed before it too. In the review the pool handed out a different connection object at the next checkout, so the old mark did not apply to it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A caller's BEGIN is now marked inside its own PostgreSQL transaction, so the mark cannot outlive it and there is no list of connections to clean up.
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
