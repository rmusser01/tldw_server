---
id: TASK-16410
title: Converge native Notes and Chat sync database histories
status: Done
assignee:
- '@codex'
created_date: '2026-12-10T17:17:00Z'
updated_date: '2026-12-10T18:36:02Z'
labels:
- sync
- migrations
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve populated current-dev and sync-checkpoint home databases when serving Notes, Chat, files and Reading List together.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both native SQLite and PostgreSQL installations upgrade each authentic history to the same supported schema with intact records, indexes, ownership policies and sync receipts.
- [x] #2 Unknown and mixed catalogs or failed upgrades preserve the original contents and version.
- [x] #3 Notes, Chat and file sync work through product routes while Reading-only enrollment preserves its scope.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: Docs/ADR/312-converge-native-notes-chat-sync-histories.md
Reason: installed SQLite and PostgreSQL histories reused schema numbers.
Reconcile native migrations and runtime routes, verify against populated versions, test rollback and role enforcement, then exercise the paired products.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Native ChaChaNotes histories now converge at SQLite 92 and PostgreSQL 98 on server dev 5dc32728de. The migration distinguishes the checkpoint Notes/Chat schemas from Study, Persona, conversation scope epochs and workspace tool-binding revisions on dev. It preserves Notes, ordered files, review undo state, native revisions and restricted-role reads. Unknown catalogs and failed upgrades leave durable source data and the version intact.

On December 11 dev used the previously joined marker for native Note and conversation pins. SQLite 93 and PostgreSQL 99 distinguish both installed heads by their catalogs, retain the existing pin values or sync receipts and add the missing half in one transaction. The pinned and joined release constructors supplied independent fixtures for both backends.

A closed rejected SQLite database acquires no new sidecars. A live reader can update SQLite's transient SHM reader marks. The normal open path uses a read-only transaction for live WAL and preserves durable DB/WAL bytes. An orphan WAL or hot rollback journal is verified using a stable private copy before recovery.

Fresh personal enrollment reserves an empty canonical home. Notes, Chat and Chat files require that installation's selection on that dataset. Existing legacy homes retain their contract. New purge decisions require Notes selection, and existing deletion obligations and offline peer acknowledgments remain durable. Chat file sync preserves ordered images, and a quarantined Notes original remains protected until eligible peers acknowledge the purge.

Verification included 69 SQLite/structure/receipt checks, 107 integration checks including all 27 PostgreSQL historical and serving-role cases, 179 file/Notes/retention/API cases, 78 profile/Reading/Chat file cases, 34 current-dev workspace-revision cases and 437 web UI tests. Chatbook verified the companion through mounted Settings, normal product reads, restarts and backup recovery. Bandit reported zero medium-or-higher issues at medium confidence across changed server modules and no parse errors. The complete review used targeted checks. This work is local to codex/sync-history-integration-20261210.

[ADR-312](../../Docs/ADR/312-converge-native-notes-chat-sync-histories.md) · [Populated fixtures](../../tldw_Server_API/tests/DB_Management/fixtures/README.md) · [Product architecture](../../Docs/Architecture/notes-sync.md)
Reviewed #4766 at 5a34ac8d47. Reproduced the shared UI lint failure at SavedChatFileComposer.tsx:63. Moved the download capability check into the typed service. Added a missing, POST-only and GET contract regression. All 293 saved-file and history tests, the full frontend typecheck with locked dependencies, and the 6,775-file shared UI lint passed. No ADR change. Hold as requested for migration, access-control and paired Chatbook interoperability review. The six server conflicts against 6ede96968d and ID collisions still need reconciliation.
Renumbered for #4766 because #4473 already uses TASK-16167. Reconciled the Sync decision index with dev and earlier open PRs. ADR-312 through ADR-318 carry the same decisions and statuses. No new architectural rule.
Integration with dev 121f3a9aaf retains the v93 SQLite and v99 PostgreSQL outbox where installed, discriminates the other released layouts and verifies lookup, replay and preservation of pending data across reopen. The four upgrade probes passed on the integrated code. The earlier migration, recovery and publication runs are documented in the PR review. Paired Chatbook #4140 still has its own conflicts and failing checks.
Replayed #4766 on dev 121f3a9aaf. Two PostgreSQL history checks inherited another request user. Reproduced both with that outer context, verified a non-owner cannot read the private revision, then checked the stable owner revision after reopen. All 1,829 cases in the 65 changed backend test modules passed, along with 1,455 tests in 25 changed shared UI suites. All 13 live Chatbook tests at 806b5fe259 passed on disposable SQLite homes, including both Settings choices, rollback and deletion recovery, files, interrupted enrollment, and shared access. WebUI typecheck and OpenAPI checks passed. The shared UI package had the same 34 test type errors byte for byte as clean dev. Scoped ESLint had warnings but no errors. Against both parents the 205 Python files added no Ruff findings and Bandit flagged only test assertions. Keep off the merge queue while paired Chatbook #4140 has conflicts and failing CI.
The December 2 sync records from 91d086fcebd are now grouped under this task. The original IDs 15920, 15931, 15940, 15948, 15932, 15943 and 15942 map respectively to TASK-16410.1 through TASK-16410.7. Child suffixes are unchanged. This keeps unrelated work at its existing IDs.

The records cover permanent deletion, independent ledger custody, recovery checks, Notes route access, populated first link, legacy revision reporting and the paired Chat and Media transfer tests. For the supported schema history use ADR-312. The original decisions 122–125 now appear as ADR-313 through ADR-316. Historical test results and unchecked completion items remain as recorded.

ADR required: no
ADR path: N/A
Reason: restoring task history changes no application or storage policy.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both installed native histories upgrade and reopen safely on SQLite and PostgreSQL. The current server and Chatbook exchange Notes, Chat, managed files and Reading List bookmarks under explicit product enrollment.
<!-- SECTION:FINAL_SUMMARY:END -->
