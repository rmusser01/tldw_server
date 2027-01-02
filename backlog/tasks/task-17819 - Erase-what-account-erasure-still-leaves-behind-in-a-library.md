---
id: TASK-17819
title: Erase what account erasure still leaves behind in a library
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Account erasure leaves three kinds of data behind. All three are older than the workspace category (TASK-17737): (1) files made by Studio in the user's outputs folder, with their rows in the Collections database, which no category covers; (2) sync_log rows that still hold the text of deleted chat messages; (3) on SQLite, chats with an old device label in client_id, because _erase_chat_messages filters by the account id.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Erasing an account's data removes Studio output files and their Collections rows
- [ ] #2 No sync_log row keeps the text of an erased message
- [ ] #3 On SQLite, chat erasure covers chats with a legacy device label
- [ ] #4 The preview counts match what is erased
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-28 (TASK-18530): chat erasure now also removes sync_log snapshots of chats and messages deleted for good earlier, so item 2 is done except for PostgreSQL rows of a converted library that carry an old device label. Item 3 is open and needs the owner's decision: test_chat_erasure_keeps_unbound_receipt_tombstone and test_chat_erasure_preserves_pre_receipt_database_support require that a chat with another label and no receipt stays. Erasing it would reverse that rule, and the deletion cannot be undone. Copies of chat text in the same file follow the other rule: they go unless a receipt proves another owner.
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
