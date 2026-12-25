---
id: TASK-15747
title: Verify saved chat titles, branch files and local history erasure on dev
status: Done
labels:
- webui
- chat
- storage
- audit
references:
- TASK-15723.401
- TASK-15723.402
- TASK-15723.412
- TASK-13260.34
- TASK-15428
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3746
- Docs/ADR/049-chat-history-selection-ownership.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reconcile TASK-15723.401, TASK-15723.402 and TASK-15723.412 from the WebUI audit in PR #3732 against dev at 0cb8fe10f705ab2b14e46925783c4fdc49b53a51. The findings concern saving a local title, reopening an ordinary or comparison fork with its files, and erasing history-owned attachments.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identify the upstream local title fix and verify an edited title survives remount in the actual header and IndexedDB.
- [x] #2 Identify the upstream fork fix and verify ordinary and comparison child files, retrieval settings, independent removal, empty context, write rollback and context presentation.
- [x] #3 Identify which erase operations users can invoke, verify attachment ownership, cancellation and failure with real storage, and record any direct-helper limitation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Local titles (.401). Commit 660514c4fba4628c4f032e6a33bcc746a4393783 routes Header.tsx:101,191 through useActiveChatTitle.ts:123. A mounted Header read a seeded local title, committed a keyboard rename, and displayed the saved result after unmount and remount. A separate IndexedDB read confirmed the edit. Existing coverage exercises save feedback and stale-owner handling.

Ordinary and comparison branches (.402). Commit da0f1cd3a348583fbce5115e134cb287269a746b keys attachment rows by the new session, assigns fresh IDs to retained files and writes them alongside the child (db/dexie/branch.ts:451,514). Both real Dexie paths reopened with the fixture text, retrieval enabled and the saved literal prompt. Removing a child file preserved the source. A source without an attachment row forked successfully, and a rejected file write left only the source history, messages and attachment. The public branch action supplied the saved child context and literal prompt to its view (hooks/handlers/messageHandlers.ts:854).

Attachment erasure (.412). Commit ffafe6500a18e0a13c8f9258361cfe6ea20cd05f includes sessionFiles in the single and full-clear Dexie transactions (db/dexie/chat.ts:451,469). A mounted /chat legacy drawer with the real Ant Design confirmation and Dexie preserved two conversations and all five row types on Cancel, removed all on Delete, and surfaced an error while preserving the database for a pending settings save. Direct success controls passed for single, date group and clear. Injected attachment-write failures rolled back single and clear, including file contents and the retrieval flag.

Separate helper limit for .412 acceptance criterion 2. On this dev revision and the audit revision, components/Option/Sidebar.tsx hard-codes showLocalChats to false. On dev line 90 sets it and line 863 gates the single and group controls. The current On-device list (components/Common/ChatSidebar/LocalChatList.tsx:743) opens or previews rows. The local restoreChat helper has no shipping UI caller. Calling deleteHistoriesByDateRange directly still commits a separate transaction per selected history (db/dexie/helpers.ts:1250). With two selected histories and a pinned control, an outstanding settings save or an injected attachment write failure on the second history left the first removed. This helper-level limitation reproduced twice in real Dexie. The supported drawer control is Clear all (WebLayout.tsx:679).

Validation on unmodified dev used 229 passing existing tests across 16 suites and 14 targeted real-Dexie checks across four disposable suites. The two direct-helper interruption observations above are additional. Existing coverage includes 18 Next title checks, 128 shared header and branch checks, 51 on-device and settings checks, and 32 migration and drawer ownership checks. The duplicate search covered 109 open PRs and their overlapping hunks. PR #3746 changes chat backup import/export ownership. ADR-049 governs local chat ownership. The implementation respects the existing architecture. Bandit and compile checks apply to executable sources, and the only changed file is this Markdown record.

The local runtime used Node 25.6.0, React 18.3.1, Vitest 4.0.18, Dexie 4.2.1 and a disposable IndexedDB test adapter. The application used synthetic local conversations and attachments.
Published with the related upstream audit reconciliation in https://github.com/rmusser01/tldw_server/pull/3758 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The current WebUI preserves local title edits and forked file context. Confirmed clear removes its attachment rows and guarded clear preserves the stored data. The original attachment orphan also cleared through successful direct single and range calls. The unexposed date-group helper still permits partial deletion across multiple histories if a later history fails.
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
