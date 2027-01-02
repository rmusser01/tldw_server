---
id: TASK-17739
title: Stop savepoint transactions from losing writes on PostgreSQL
status: Done
labels:
- database
- postgres
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CharactersRAGDB.savepoint_transaction() and transaction(preserve_existing=True) join a transaction that an earlier plain read (execute_query without read_only=True) left open in the same PostgreSQL operation. Nothing commits it, so the write is discarded when the connection goes back to the pool, and the caller still sees success. A probe on PostgreSQL showed it: list_workspace_sources() followed by a savepoint_transaction() update in one chacha_operation left the row unchanged. SQLite is not affected. The sync outbox drain and the legacy persona memory backfill had each worked around the fault in their own place (Docs/Development/2026-11-12-ux-burndown/wave12-log.md, core/Persona/memory_integration.py). It was found again in the Claim Ledger work, which is not on dev yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every remaining caller is checked for a plain read earlier in the same operation, and the affected ones are listed.
- [x] #2 On PostgreSQL, a write through the helper after a plain read in the same operation is still there when another connection reads it.
- [x] #3 A transaction that the caller opened explicitly is still decided by the caller, and a failed compound write still rolls back alone.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: psycopg opens a transaction on the first read that is not marked read_only. savepoint_transaction() and transaction(preserve_existing=True) took that open transaction for work of the caller, joined it and left the commit to nobody. preserve_existing was added in 461450dbac8 to protect real pending work of a caller, so that had to stay.

Fix: one rule in BackendManagedTransaction. An open transaction without a PostgreSQL transaction ID (txid_current_if_assigned() is NULL) has written nothing and locked no row, so the helper commits it. A pending write, a row lock, or a db.transaction()/backend.transaction() block is still decided by the caller.

The first version of this rule also committed a transaction that the caller had opened with BEGIN and not used yet. An existing test (test_setup_event_writes_join_driver_owned_transaction) caught that on PostgreSQL. The backend now remembers a BEGIN until the next transaction starts, and the driver's own transaction() block counts too. Limits, recorded in ADR-080: an ID does not show a transaction-scoped advisory lock or setting, or a LOCK TABLE below ACCESS EXCLUSIVE, and a BEGIN on a raw driver cursor is not seen. A code search found neither outside a transaction block.

Callers checked: every function that writes through the helper, against the 179 public reads that are not marked read_only, first by a static search across the app and then by reading each hit.

Affected, each already worked around in its own place before this fix:
- Sync outbox drain (UX burndown wave 12).
- Legacy persona memory backfill (core/Persona/memory_integration.py, _reconcile_existing_backfill). Its comment describes this fault.
- Claim Ledger decisions, rechecks and comparisons, on a branch that is not on dev yet.
No other route was found that loses a write today.

Not affected, and why:
- Every earlier read is read_only: flashcard review, assistant turns (flashcards, quizzes), persona setup events, character memory archive and extraction, save to knowledge with Sync on, world book import, clone and bulk add, document generation jobs, OpenWebUI attachment hydration.
- No earlier read: dictionary import, APKG import, workspace migration.
- The write is inside an explicit transaction: automatic chat summary, chat settings, message edits, greeting selection, model selection, study suggestion publishing, study pack jobs, sync outbox arming, purge retention, chatbook conversation import.
- A normal transaction commits between the read and the write: chat creation with a greeting, OpenWebUI chat import, web clipper. The final clip status was also checked through the real /save route on PostgreSQL with the old rule and the new one: it was saved both times.
- restore_chat_session: the open read comes after the write.
- Automatic memory extraction after a reply runs in a database operation of its own.
- VN asset packs: that repository refuses PostgreSQL.

So the fix closes a trap that had been hit three times, not a loss users are known to see now. The search follows function names, so a call through a dynamic name could be missed; the shared fix covers those too.

Tests, all on PostgreSQL 18:
- New file test_chacha_savepoint_after_read.py, 30 cases. 5 failed before the fix, and 10 failed on the first version before the BEGIN repair. All pass.
- The existing PostgreSQL suites of the callers and of the database layer. On the repaired code: 67, 58, 49, 107 and 77 passed. Two more runs, 87 and 124 passed, started around the time of the repair and may have used the first version. On the first version, before the repair: 174, 185, 119, 302, 287, 126 and 80 passed.
- The setup of three tests failed once each on a very busy machine, before any test code ran: once on the 100 ms lock limit that the test file sets, once on a connection that broke, and once because no connection was free within 30 seconds. All three tests passed when run again (43 passed with their neighbours).
- Ruff, mypy and Bandit report nothing new in the touched files.

Known failures that this change does not cause, both in tests that run only on SQLite, where this code is not used:
- test_failed_retry_handles_legacy_metadata_reads[invalid-json] fails the same way without the change.
- test_inherited_workspace_chat_keeps_startup_binding_and_memory_policy_on_resume[read_write] answered 503 in one long run. It was not run without the change.

On dev f68165824d8 (2026-12-23), where this change lands without the Claim Ledger:
- Without the fix 7 of the 30 new tests fail. With it all pass, together with the 33 structure pins (63 passed).
- PostgreSQL suites of the callers and the database layer: 108, 129, 58 and 49 passed, 2 skipped because those cases exist only on SQLite.
- run_local_ci.py --fast --no-pytest: compileall, Ruff, mypy, repo guards and Bandit pass. Its changed test file is the new one above.
- dev has one more use of the helper than the branch that was searched, in VNAssetPacks_DB.py. That repository refuses PostgreSQL.

ADR required: no. ADR-080 already covers the behaviour. It gets one consequence line with the limits. Follow-up: TASK-17742.
Review by Fable on 2026-12-23. All five findings are fixed:
- Important: when another thread of the same operation was still running a read, the helper joined and the write was lost. It now waits for that read and then applies the rule. Both cases of the new two-thread test failed before the fix.
- The BEGIN mark could outlive its transaction. Fixed as TASK-17742.
- ADR-080 now also names a chosen isolation level, a caller's own SAVEPOINT, DECLARE, a BEGIN after another statement in one string, and wal_level.
- The tests where the caller decides now also run inside chacha_operation. The file grew from 30 to 62 cases, all passed.
- The file now runs in the chacha-owner-isolation job, which tests ChaCha on PostgreSQL. That job is skipped for pull requests into dev, so for this change the local runs are the evidence.
Fable then checked these fixes: no fault in the code. Its four minor points (two wrong sentences, a longer sleep in the two-thread test, two more limits in ADR-080) are fixed as well.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
On PostgreSQL a write through savepoint_transaction() or transaction(preserve_existing=True) is now committed when an earlier plain read had only left an empty transaction open. Work that a caller still has pending, a row lock, a BEGIN and an explicit transaction block are still decided by the caller. Three places had already hit this fault and worked around it. No other route was found that loses a write today. The limits are in ADR-080.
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
