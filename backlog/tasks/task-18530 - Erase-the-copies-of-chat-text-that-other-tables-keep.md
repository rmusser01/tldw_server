---
id: TASK-18530
title: Erase the copies of chat text that other tables keep
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Account erasure removes chats, messages, ratings and their sync-log copies, but some tables hold chat text without a link to the chat. The review of the 2026-12-28 dev merge into PR 5986 confirmed that generated_documents (title and content) and chat_macro_runs (arguments, context snapshot, final output) keep their rows after both the chat and the workspace erasure. By schema, generation_jobs.result_content, native_chat_operations.canonical_request_json, buddy_turns.conversation_title and feedback_idempotency (issues, user_notes) look the same. This also applies to the chat erasure that is already on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every table that can hold a subject's chat text is listed, with a decision to erase it or a reason to keep it
- [x] #2 Chat and workspace erasure remove those rows for the subject only, on SQLite and PostgreSQL
- [x] #3 A test puts a marker in every such table, erases, and finds the marker in none of them
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Every table is listed with a decision in Docs/Design/chat-erasure-inventory.md. chacha/chat_copies.py erases the copies inside the chat database for chat and workspace erasure on both databases. test_dsr_chat_copies.py searches every table for a marker. Stores outside the chat database are TASK-18531, 18532 and 18533. ADR required: no, this extends the existing erasure categories.
Opus review 2026-12-28: no critical faults. Fixed: other owners' rows in one SQLite file, old cluster titles, imported chat documents, typed memories copied from the personalization store, lock order and updated_at. PostgreSQL tests now use the restricted role. Remainders are listed in the inventory and in TASK-18532.
Re-review and live check 2026-12-28: erasure now also removes the fork titles and the sync_log snapshots of chats the user had deleted for good earlier. The live check found the second one. The same question for media and notes is TASK-18534.
Review round 4: FTS5 optimize kept every erased word for chats of about 85 to 255 messages of 60 words (SQLite 3.49.1, 3.50.4 and 3.51.0). The search indexes are now emptied and filled again from the remaining chats, which left none in any measured case.
Review round 5: the refill first left out live messages without text, which made their later deletion fail as a damaged file. It now uses the same conditions as the triggers, with a test. The merge problem from round 4 also occurs at other lengths, such as 1,455 and 2,000 messages.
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
