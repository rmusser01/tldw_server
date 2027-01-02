---
id: TASK-18530
title: Erase the copies of chat text that other tables keep
status: Done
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
Verification 2026-12-28 on 9d17c4e27c3: test_dsr_chat_copies.py 16 passed (SQLite, and PostgreSQL with the restricted role). Live SQLite server: a 200-message chat, two forks, a rating and a dictionary run were erased, no table held the text, and the 200 test words left the search index. Wide run of 48 related test files, partly on earlier commits of this branch: 1469 passed, 13 skipped, 6 failed. The six are test_reopen_repairs_compare_normalized_binding[sqlite-*], which also fail on dev 97be8beabe9 without this change. Local CI (compile, ruff, mypy, guards, bandit) passed, and mypy without Pydantic passed on d2afb48ad98.
Opus review of PR 6095, 2026-12-28, by a reviewer without the earlier context. Fixed: pieces of unfinished uploads (research_chat_chunks, and research_studio_chunks with the workspaces), persona turns of sessions bound to a workspace chat, two lock orders on PostgreSQL, one of which let a running persona turn write an erased transcript back, gaps in the guard and other tests, and wrong inventory lines. Chats with an old device label stay: the owner decides in TASK-17819. TASK-18531 became TASK-18571. New follow-up: TASK-18572. Tests: 17 erasure tests passed (9 SQLite, 8 PostgreSQL). Related suites: 672 passed, 13 skipped, 6 failed. The six test_reopen_repairs_compare_normalized_binding cases also fail on dev and are fixed in TASK-18560.
Last review round, 2026-12-28: ready to merge. Chat and workspace erasure now take the advisory lock of the transcript writers instead of locking session rows, which could deadlock with deleting a chat or focusing a live session. A test pauses a real persona turn during an erasure on PostgreSQL: without the lock the erased text comes back, with it nothing is left. Rerun after this change: 244 passed, 7 skipped (18 erasure tests, the persona transcript, account erasure and workspace deletion suites).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat and workspace erasure now remove the chat text that other tables of the chat database keep: generated documents, jobs, macro runs, Buddy turns, voice sessions, dictionary activity, persona memories and transcripts, fork requests, rating keys, cluster titles, unfinished uploads, sync snapshots and the SQLite search index. Fork keys stay used, so an erased fork cannot be made again. Not covered, with tasks: synced copies (TASK-18571), other per-user stores and small remainders (TASK-18532), monitoring, jobs, logs and backups (TASK-18533), media and notes snapshots (TASK-18534), unused SQLite pages (TASK-18535), chats with an old device label (TASK-17819).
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
