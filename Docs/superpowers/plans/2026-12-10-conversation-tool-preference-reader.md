# Owner-Scoped Conversation Tool Preference Reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Read an existing owned conversation preference and prove reset cannot reuse earlier revision evidence.

**Architecture:** One private, FK-backed revision slot in an unregistered schema, one committed ChaCha SELECT, and a typed adapter into the existing deny-only capture.

**Tech Stack:** Python 3.12, SQLite, PostgreSQL, pytest.

**Spec:** [Owner-scoped conversation tool preference reader](../../Design/2026-12-10-conversation-tool-preference-reader.md).

## Global Constraints

Keep the preview route unmounted. No Workspace binding writes or live dispatch; no preference writer, startup migration, or deployment operation. Install the schema only in disposable fixtures. Use the official PostgreSQL fixture, not an ambient or shared backend.

## Review Focus

- Empty, reset, repeated reset and re-created values must never validate an earlier witness.
- Old revision updates, slot deletion and SQLite replacement must not erase the revision fence.
- Foreign, moved, deleted and re-created parent scope must not read an old slot.
- Missing slots/guards and malformed JSON must refuse, not behave like verified absence.
- The reader uses a committed read, not the caller's writer or uncommitted data.

### Task 1: Read and prove revision freshness

**Files:** `tldw_Server_API/app/core/DB_Management/chacha/conversation_tool_preference_schema.py`, `tldw_Server_API/app/core/DB_Management/chacha/conversation_tool_preference_store.py`, `tldw_Server_API/app/core/Workspaces/conversation_tool_preference_reader.py`, `tldw_Server_API/tests/DB_Management/test_conversation_tool_preferences.py`. Extend the existing `chacha/context.py` committed reader to select an optional PostgreSQL SELECT only after it finds an already-ready backend.

**Interfaces:** `conversation_tool_preference_schema(*, postgres: bool)` returns fixed DDL statements (no invocation from production). `read_owned_conversation_tool_preference(ctx, *, scope)` returns a revision and raw payload, or `None`. `read_conversation_tool_disables(db, *, scope)` returns the existing immutable deny observation, or `None`.

- [x] Run a red test for the missing committed reader. Add reset, stale transition, scope, guard drift, corruption, and transaction tests on both engines.
- [x] Implement the private schema, committed owner-scoped SELECT and typed adapter. Apply the schema only to the official isolated test targets. The backend-refresh regression also went red before query selection was moved into the committed read.
- [x] Run isolated SQLite and required PostgreSQL tests; verify the previous admission and Persona policy suites, shard/Docs/Backlog guards, Ruff, compilation, and raw touched-scope Bandit. Independent Superpowers review and follow-up verified the SQLite key, parent guard, PostgreSQL policy and payload fixes.
- [x] Append verified evidence to [TASK-13246](../../../backlog/tasks/task-13246%20-%20Define-and-implement-Workspace-Persona-tool-profile-parity.md). Keep the commit local; do not change or arm #4453.

Final selected run: 149 passed, including all 41 preference-reader cases. Registration, first-slot provisioning, a trusted writer, purge-role and restore fencing, and any deployed admission are outside this slice.

### Task 2: Qualify ordinary Trash, restore and purge without activation

**Files:** `tldw_Server_API/tests/DB_Management/test_conversation_tool_preferences.py` and the [reader design](../../Design/2026-12-10-conversation-tool-preference-reader.md). Do not change production code, register a schema, add a writer, or mount any route.

- [x] Use the real ChaCha store and require a file-backed SQLite writer with foreign keys on. Reuse the official isolated PostgreSQL non-owner runtime fixture; install the proposed schema under the fixture owner and grant that runtime only SELECT on the private table.
- [x] Assert Trash keeps the physical slot, restore retains the preference under a refreshed scope, and permanent purge deletes only the intended slot. Recreating the same ID must show no inherited slot and a new incarnation.
- [x] Rerun the complete reader suite on both engines, verify static and documentation checks, and record independent Superpowers review and the remaining registration, provisioning and whole-restore bounds.

Final selected run: 49 passed with no skips (43 reader cases and six Docs/Backlog checks). Both lifecycle cases passed, including purge as the PostgreSQL non-owner without direct sidecar write privileges. Superpowers re-reviewed the corrected scope teardown, tombstone epoch, committed cascade and column privilege checks. [TASK-13246](../../../backlog/tasks/task-13246%20-%20Define-and-implement-Workspace-Persona-tool-profile-parity.md) tracks the remaining prerequisites: first-slot provisioning, other purge writers and whole-database restore.

No new ADR is needed for this fixture-only verification. It does not approve storage activation or revise proposed ADRs 071, 079 or 121.

### Task 3: Verify remaining conversation purge writers

**Files:** `tldw_Server_API/tests/DB_Management/test_conversation_tool_preferences.py`, `tldw_Server_API/tests/DB_Management/test_workspace_chat_startup_privacy.py` and the reader design. Keep the schema fixture-only and leave production writers and serving configuration unchanged.

- [x] Trace Workspace hard deletion through the existing per-conversation cascade on SQLite and PostgreSQL; it includes already-trashed chats.
- [x] Run the actual Workspace store against owned, live and trashed chats under the same two database roles as Task 2. Observe committed physical deletion and preservation of an unrelated Workspace's preference.
- [x] Verify the receipt-aware and legacy-fallback chat erasers on disposable SQLite using their actual writer settings. Document supported paths separately from full deletion orchestration, PostgreSQL support and whole-database restore.
- [x] Rerun the complete reader suite and touched-scope checks, obtain Superpowers review, and record the bounded evidence in TASK-13246.

All 45 reader tests passed, including the two Workspace hard-delete cases. The final privacy and Docs/Backlog run had 19 passes and three existing PostgreSQL skips for the SQLite-only eraser. Removing the cascade from fixture-only DDL was caught by all three new privacy cases. With the exact schema restored, both actual SQLite erasers cleared the intended slots and retained the unrelated ones. Superpowers reviewed the current Trash flag, independent ownership predicates, committed row checks and unchanged receipt tombstone.

The complete run exposed a stale six-field Chatbook export assertion on both engines. The corrected test pins the existing 14-field graph format under [ADR-138](../../ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and checks that neither receipt-specific keys nor digest values appear inside the exported graph. No exporter behavior changed.

ADR required: no for test-only verification. First-slot provisioning and whole-store restore fencing remain open. The SQLite chat erasure tests do not qualify a PostgreSQL shared-content erasure path or the full administrative workflow.

### Task 4: Characterize whole-store restore

**Files:** `tldw_Server_API/tests/DB_Management/test_conversation_tool_preferences.py` and the reader design. Use the existing SQLite snapshot and restore helpers only on a pytest-owned file; do not exercise a serving restore or change its behavior.

- [x] Trace the trusted capture and projection inputs, and the SQLite copy/lock boundary. The snapshot contains the row-local preference and scope fences; the SQLite helper does not control the lifetime of an in-memory capture.
- [x] Snapshot verified absence, commit a narrower preference and move the chat out of scope, then restore the snapshot and reread through a fresh handle. The diagnostic reported neither retained input was refused after restore.
- [x] Keep a characterization test of the repeated inputs, not an expectation that stale evidence should be accepted. Document the registration gate and the difference between the SQLite replay and PostgreSQL offline recovery policy.
- [x] Finish both reader backends and admission checks, static and Docs/Backlog checks, and an independent Superpowers review. Record the bounded result in TASK-13246.

The disposable SQLite diagnostic reached the expected assertion failure: neither retained input was refused once the snapshot replayed the old preference and scope. The committed test keeps the live refusal controls and the restored equality assertion only. It neither qualifies an admission fence nor enables any consumer.

Final selection: 113 passed, no skips (46 reader, 37 admission, 23 backup integrity, one existing SQLite private-receipt recovery case and six Docs/Backlog checks). PostgreSQL was used for reader coverage, not restore. Superpowers confirmed the test boundaries and that the design accounts for both C09 and legacy PostgreSQL paths. ADR required: no for characterization. A verified restore fence, first-slot provisioning and PostgreSQL privacy erasure remain prerequisites for registration.

### Task 5: Rehearse an offline consumer handoff

**Files:** `tldw_Server_API/tests/DB_Management/test_conversation_preference_offline_handoff.py` and the reader design. All consumers, locks, startup state and restored bytes belong to one pytest fixture. Do not wire a production restore guard or activate the schema.

- [x] Reuse native `FileLock`, spawned consumers, and existing SQLite backup/restore helpers. Model only a single owned consumer slot; startup uses a separate fixture readiness marker.
- [x] Verify a worker still holding a frozen turn blocks a restore even after releasing its database handles. Without the test harness's lifetime barrier, the diagnostic unexpectedly restored the file while the worker was alive.
- [x] Join the old worker, exclude startup during restore/validation, and reopen only after a new committed read of the intended preference. A corrupt backup and a copied database missing the slot leave startup closed.
- [x] Run reader, handoff, admission, backup and Docs/Backlog checks with Superpowers review. Record the bounded result in TASK-13246; the real restore gate remains unimplemented.

The diagnostic with only the fixture lifetime lock removed failed at the expected restore-refusal assertion. With the lock, a still-serving worker and an in-verification contender both excluded startup or restore as appropriate. The refused restore left the main file and SQLite sidecars byte-identical. After confirmed worker exit, only a verified exact snapshot reopened the fixture. Both a missing owned slot in an intact schema and a corrupt snapshot remained closed.

The combined selection passed 116 tests with no skips. After Superpowers findings were addressed, all three handoff variants passed again; the other 113 selected cases were unchanged. Ruff, bytecode-free compilation, raw Bandit and shard coverage passed. ADR required: no for a single-consumer rehearsal; a shared production restore control still needs a separate decision and deployment proof.

### Task 6: Refuse unmanaged restore of preference state

Keep schema registration, preview routing, binding writes and live dispatch off. Until a trusted recovery owner exists, treat the reserved preference relation on either side as a production refusal, not an offline confirmation prompt. Ordinary unprotected restores and backup creation must keep working.

- [x] Trace the managed SQLite, legacy file-copy, managed PostgreSQL and direct deployment rollback paths. A database lock, zero-session probe or operator flag cannot authorize copying preference state.
- [x] Verify managed SQLite and the legacy file-copy helper refuse any protected source or destination before its overwrite. Test both directions, unchanged destination bytes, a missing destination, and unprotected controls. Include retained WAL and the Chroma directory before replacement.
- [x] Account for PostgreSQL and the direct deployment rollback separately. Verify the same archive bytes reach inspection and restore, and use a read-only catalog transaction on the explicit target. Do not qualify schema registration by assuming these paths inherit the SQLite gate.
- [x] Run the complete relevant checks, use Superpowers review, and record exact supported paths and remaining recovery constraints.

Superpowers findings were addressed with the retained-WAL, Chroma, archive, catalog, Compose connection and client-authentication regressions. The factored unit/SQLite selection passed 294 cases, and its 25 PostgreSQL skips match earlier passed PostgreSQL variants. The final follow-up selection passed 183 affected cases, with overlap. Nine live PostgreSQL cases passed without skips, including a reserved-name index represented by its primary-key constraint; the six Docs/Backlog guards are separate. No deployed rollback or schema activation was attempted.

### Task 7: Rehearse a two-consumer drain and restart

**Files:** the existing `test_conversation_preference_offline_handoff.py`, reader design, and TASK-13246. Extend the fixture's `_worker` with a separate slot lease and a shared startup lock. A single fixture controller owns the exact original child processes and the readiness marker.

- [x] Start two consumers holding detached turns. Close fixture readiness, join only one, and prove a fresh process cannot refill its slot. Exercise both drain orders; the remaining worker can still project its retained turn, and copying must refuse even though SQLite grants an exclusive lock.
- [x] Confirm both original processes exited before copying the fixture snapshot. Exclude startup during readback, and reopen only after the exact expected committed read. Require startup to stay unavailable after interrupted verification or a successful copy with the same names but a different revision. Confirm slot 1's lease also excludes a duplicate while its original worker holds a detached turn.
- [x] Run the complete handoff and related SQLite/admission checks, request Superpowers review, and record the exact result and remaining production evidence in TASK-13246. Leave the production refusal, schema registration, preview route, binding writes and live dispatch unchanged.

The first red control copied after only one known consumer exited; the second published readiness after comparing only disabled names. Both failed their intended assertions. The affected SQLite/admission selection passed 83 cases with no skips; the final complete handoff suite passed six cases without skips, overlapping that selection. Superpowers re-review closed both the exact-read and occupied-slot findings. No production execution or activation was attempted.
