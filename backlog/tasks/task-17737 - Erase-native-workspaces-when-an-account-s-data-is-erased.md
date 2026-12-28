---
id: TASK-17737
title: Erase native workspaces when an account's data is erased
status: Done
created_date: 2026-12-23 00:28
labels:
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data subject erasure removes media, chats, notes, embeddings and audit events, but no workspace rows. Private claim reviews and comparisons are removed with their workspace, so today they remain after an erasure request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An erasure request removes the owner's workspaces with every private child on SQLite and PostgreSQL.
- [x] #2 Other owners' workspaces are untouched.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The erasure service has a workspaces category. It runs in the owner's own scope, hard-deletes every workspace the account owns with its private children, releases clone reservations and ends shares. Both admin screens offer the category.
Second review: account erasure now covers a SQLite library's older workspaces that carry a device label, ends every workspace share and link of the owner before it deletes anything, and fails the category if a share cannot be ended.
2026-12-28: merged dev 97be8beabe9. Its resumable erasure (TASK-15721.1519/.1520) met our workspaces category. Workspace erasure now also removes the sync-log copies of the chats it deletes, and a recorded erasure fails when the library has disappeared since the preview.
2026-12-28 review of the merge: chats that arrive during workspace erasure now make the run fail instead of leaving log copies, and a rated chat no longer blocks erasure on SQLite (chat erasure on dev had the same fault). Other tables with chat text: TASK-18530.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Erasure tests on SQLite and PostgreSQL remove the owner's workspaces, ledgers and comparisons and leave another owner's untouched (test_claim_review_store.py, test_dsr_sqlite_erasure_integration.py, test_data_subject_requests_api.py). Admin screen tests cover the new category. Bandit: no new findings. Known limit: the stand-alone admin screen still does not list embeddings, as before.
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
