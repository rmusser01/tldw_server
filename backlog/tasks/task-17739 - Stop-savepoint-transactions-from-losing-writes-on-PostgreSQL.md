---
id: TASK-17739
title: Stop savepoint transactions from losing writes on PostgreSQL
status: To Do
labels:
- database
- postgres
dependencies:
- TASK-17738
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in TASK-17738. CharactersRAGDB.savepoint_transaction() and transaction(preserve_existing=True) join a transaction that an earlier plain read (execute_query without read_only=True) left open in the same PostgreSQL operation. Nothing commits it, so the write is discarded when the connection goes back to the pool, and the caller still sees success. A probe on PostgreSQL showed it: list_workspace_sources() followed by a savepoint_transaction() update in one chacha_operation left the row unchanged. SQLite is not affected. The Claim Ledger and comparison stores now use transaction(), and the sync outbox drain was fixed the same way earlier (Docs/Development/2026-11-12-ux-burndown/wave12-log.md). About a dozen other modules still use the helper, including flashcards, conversations, personas, notes trash purge, web clipper and VN asset packs. Whether a real route of theirs reads first and then loses a write has not been checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every remaining caller is checked for a plain read earlier in the same operation, and the affected ones are listed.
- [ ] #2 On PostgreSQL, a write through the helper after a plain read in the same operation is still there when another connection reads it.
- [ ] #3 A transaction that the caller opened explicitly is still decided by the caller, and a failed compound write still rolls back alone.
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
