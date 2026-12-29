---
id: TASK-16910
title: Recover pending Chat-only Sync v2 completion saves in the scheduled sweep
status: Done
labels:
- chat
- sync
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Investigate #3182 on dev, including recovery when only Chat was selected in a reserved personal home.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify unversioned completion publishing, retry idempotence and plain-chat identity.
- [x] #2 Reproduce and correct any scheduled sweep gap for explicitly selected Chat without requiring Notes enrollment.
- [x] #3 Retain consent, legacy profile handling, and Notes safety barriers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve Docs/ADR/312-converge-native-notes-chat-sync-histories.md and Docs/ADR/034-durable-server-origin-sync-mutation-batches.md; correct the existing sweep lookup without changing consent, persistence, or worker ownership. Plan: IMPLEMENTATION_PLAN_sync_chat_3182_sweep.md. GitHub: https://github.com/rmusser01/tldw_server/issues/3182
Baseline dev 19a4d5261c includes #5050. Recheck the background sweep on a reading reservation promoted to Chat without Notes; verify device pull, retry and plain-chat identity. Python 3.11 collection failed on itertools.batched; using the project Python 3.12.13 environment.
#3182 traced on 19a4d5261c after PR #5050: the scheduled sweep used the Notes resolver. Real Chat-only reservation test left three pending rows after two passes; correction published all three once. Review found cross-product and restore risks; mixed one-row batches and restore tests reproduced three failures. Filter Chat/Notes in the owner query before LIMIT and retain Notes if its restore check fails. Two further regressions proved device selection failure charged a deferred row and a stale health check decoded its invalid payload. Independent selection failure handling and metadata-only warning read now pass. Final focused 15 passed, 93 deselected, Python 3.12.13. Ruff, compileall and diff checks passed; six-file Bandit only flagged B101 test assertions. Initial Python 3.11 collection invalid; interrupted obsolete Python 3.12 baseline not counted. Broader suite started before last two fallback fixes; track separately.
Completed all three stages of IMPLEMENTATION_PLAN_sync_chat_3182_sweep.md (removed at completion). Python 3.12.13, official temporary SQLite and PostgreSQL fixtures, simulated model provider, no live inference. Broad selection: 413 passed, 118 warnings, 0 skips/failures, exit 0. Includes 24 real Chat API and Sync second-device cases, 81 completion saves, 29 Chat materializer cases, store, drains, push/pull, PostgreSQL isolation and placeholder migration. Started before the last two fallback corrections, not a fresh run on those edits. Command: TLDW_TEST_NO_DOCKER=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -vv -ra --tb=short tldw_Server_API/tests/Sync/test_sync_v2_completion_outbox_end_to_end.py tldw_Server_API/tests/Sync/test_sync_v2_unversioned_completion_save.py tldw_Server_API/tests/Sync/test_sync_v2_chat_materializer.py tldw_Server_API/tests/Sync/test_sync_v2_outbox_drain.py tldw_Server_API/tests/Sync/test_sync_v2_outbox_push_pull_hook.py tldw_Server_API/tests/Chat/unit/test_sync_outbox_arming.py tldw_Server_API/tests/Services/test_sync_outbox_drain_service.py tldw_Server_API/tests/ChaChaNotesDB/test_chacha_sync_outbox_store.py tldw_Server_API/tests/Sync/test_sync_v2_outbox_drain_postgres_contract.py tldw_Server_API/tests/Sync/test_sync_v2_native_history_capture.py::test_rename_through_sync_keeps_a_plain_chat_plain tldw_Server_API/tests/Sync/test_sync_v2_native_history_capture.py::test_device_upsert_without_an_assistant_creates_a_plain_chat tldw_Server_API/tests/Sync/test_sync_v2_native_history_capture.py::test_create_without_a_client_id_still_goes_through_the_sync_materializer tldw_Server_API/tests/DB_Management/test_sync_placeholder_assistant_migration.py. Final overlapping selection after both corrections: 15 passed, 93 deselected, 7 warnings, exit 0. Command: TLDW_TEST_NO_DOCKER=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout -vv -ra --tb=short tldw_Server_API/tests/Sync/test_sync_v2_outbox_drain.py tldw_Server_API/tests/Services/test_sync_outbox_drain_service.py -k 'unavailable_product_selection or stale or only_the_selected_product or partial_chat or notes_restore_barrier or sweep_publishes_a_chat_only_turn or overlapping_drains or chat_drain_is_independent or sync_store_that_cannot_be_read or the_loop_wires_authnz' --show-capture=no. Compiled all 6 touched Python files. Pre-commit source checks and Ruff passed. Staged mypy ratchet passed, 4 production files, 0 new. Bandit exit 1: 309 B101 test assertions, no production findings, no other codes or errors. No PR or issue state change.
PR #5915. The original task number is also present on #5908. Reproduced the duplicate using both records. The final Sync commit passed all 24 end-to-end Chat delivery and retry cases on SQLite and PostgreSQL.
Retested the final Sync code, including both fallback fixes. All 415 checks passed on SQLite and PostgreSQL with the repository fixtures, including scheduled drain, deferred Notes, rollback, duplicate prevention and owner isolation. Ruff, shard coverage and the combined task ID check passed. No new Bandit findings outside test assertions. No live provider was used.
Review follow-up: restricted pre-PRODUCT_SELECTIONS deviceless shortcut in selected_server_origin_products to notes only so pre-selection Notes-only profiles never publish unselected Chat rows (added real bootstrap_profile regression test in test_sync_v2_outbox_drain.py); called _warn_if_stale in _drain_owner even when drain_owner_outbox returns an empty SyncOutboxDrainResult so stale deferred rows still warn once (verified end-to-end via run_sync_outbox_drain_pass); short-circuited empty product filters and coerced booleans in SyncOutboxStore.list_pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recovered scheduled publication for Chat-only homes. Keep Chat and Notes enrollment independent, exclude ineligible rows before the batch limit, retain Notes tombstones while the restore barrier is unavailable, and avoid charging or decoding deferred rows during selection errors and stale warnings.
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
