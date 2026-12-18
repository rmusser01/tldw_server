---
id: TASK-16402
title: Match flashcard and chat search text as typed
status: Done
labels:
- flashcards
- chat
- search
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Flashcard and chat search (titles and message content) matched only whole words in their exact form, so a half-typed last word ('videogame n') or another form of a word ('games' for 'game') found nothing, unlike notes search after TASK-16338. Plain text now follows the notes search box rules; text that uses FTS operators (OR, AND, NOT, NEAR, -word, column:word, word*, parentheses) keeps its current meaning.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain text in flashcard search (list and count) and chat search (title, content, paged and unpaged, title-only lookups) matches every word in any order, the last word as a prefix, quoted text exactly, on SQLite and PostgreSQL
- [x] #2 Text with FTS operators keeps its current meaning, including the literal fallback for syntax SQLite rejects
- [x] #3 flashcards_fts, conversations_fts and messages_fts use the porter tokenizer; existing databases rebuild them once from live rows on open
- [x] #4 Tests cover both backends, operator pass-through and the one-time index rebuild
- [x] #5 Operator text the index rejects ('OR' alone, 'a AND', '*', an unclosed parenthesis) never fails a flashcard or chat search on either backend, and a failed chat search on PostgreSQL leaves the connection usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plain text in flashcard and chat search now follows the notes search-box rules (shared helpers moved to backends/fts_translator.py). Text with FTS operators passes through as before; uses_search_operators() decides. flashcards_fts, conversations_fts and messages_fts use porter unicode61; messages_fts and conversations_fts are rebuilt once from live rows when an existing database opens with the old tokenizer.
Verification: test_flashcard_chat_search_as_typed.py 27 passed (live PostgreSQL included). Broad run over 70 chat/flashcard/notes/FTS test files: everything passes except tests that fail the same way on a clean d27d76c485 checkout (test_conversation_source_incarnation x2, test_media_search_fts_fallback::test_result_only_fts_failure_recounts_literal_results, test_chacha_postgres_migration_v61, v77 persona companion x3, test_chacha_postgres_close_all_connections::test_an_mcp_tool_call_leaves_the_shared_content_pool_open) and sandbox EPERM errors that pass on rerun. Two tests updated for the new behaviour: the literal-retry test now uses an operator query FTS5 rejects ('cedar -maple'), and the PostgreSQL flashcard stub expects the prefix tsquery.
Ruff and Bandit: no new findings in any changed file (counts equal to HEAD). Docs: chat search query description in endpoints/chat.py updated. Known limit kept: on PostgreSQL, '-word' only negates at the start of the query (existing normalize_query behaviour).
PR #5049 review. Reopening a database indexed deleted titles and flashcards (one hit in each raw index, zero visible). The /chat description also changed the API fingerprint. Plan: reproduce on upgrade and second open, atomically refill from live rows only when the definition changes, regenerate the API snapshot and verify both backends. No new ADR required. This follows the existing Notes FTS migration and preserves ADR-144's Flashcards lifecycle.
Completed the review plan for https://github.com/rmusser01/tldw_server/pull/5049 on dev 55e4cb962e. Red test counted 1 deleted title, 1 deleted flashcard and 0 deleted messages in upgraded FTS. SQLite rebuild now selects live rows in one transaction per index and skips repopulation after upgrade. Removed the redundant legacy title rebuild. The regression checks raw FTS and repeated opens. Passed 153 tests across the search, paging, PostgreSQL, Notes and legacy migration suites plus 16 flashcard upgrade and asset tests with seed 5049. OpenAPI fingerprint and path checks passed after regeneration. No new Ruff or production Bandit findings on 11 Python files. The new test module uses 33 assertions reported by Bandit B101.
Live UAT (2026-12-13): backend on d27d76c485 seeded a SQLite database (chats, messages, a deleted message, flashcards), then the branch opened the same database. messages_fts/conversations_fts rebuilt once with porter; 'videogame n', 'videogames', 'designs lev', 'playtest', 'photosynth' now match; the deleted message stays hidden; new, edited, renamed and deleted rows search correctly afterwards. The WebUI passes the trimmed text unchanged (useServerChatHistory, flashcards listFlashcards), so the API checks are representative.
UAT bugs, all present on dev, fixed here: flashcard search returned 500 for 'OR', 'a AND', 'NOT videogame'; chat search 500 for '*' (FTS5 'unknown special query' was not treated as a parse error); the SQLite chat title lookup had no fallback; on PostgreSQL '(', ')' and 'NEAR(' failed both searches; and a failed chat search on PostgreSQL left the shared connection in an aborted transaction so every later query failed. Fixes: sqlite_fts_rejected() in fts_translator (adds 'unknown special query'); flashcards probe operator text and search rejected text as plain text on both backends; PostgreSQL chat search does the same via _postgres_tsquery; the title lookup uses the probe-and-literal path; chat search reads pass read_only=True so a failure rolls back its own transaction. Live: every malformed query returns 200.
Tests: test_flashcard_chat_search_as_typed.py 29 passed on SQLite and live PostgreSQL, including test_postgres_failed_chat_search_leaves_the_connection_usable (fails with the read_only change reverted). Punctuation test stand-ins now accept execute_query keyword arguments. Known, unchanged: on SQLite, chat search treats 'a | b' as literal text.
On #5049 at 2ec5c7f7ef, test_flashcard_methods_live_on_the_store fails because the new dual-backend dispatcher removes the SQLite helper named in the split manifest. Extract the existing SQLite logic under that name, leaving PostgreSQL dispatch intact. No architecture change.
Retained _flashcard_search_query as the dispatcher and restored _normalize_flashcard_sqlite_query for SQLite only. The existing structure check also failed on e730145e04 and in the trial with #5050. With the correction, 150 direct tests passed, 232 passed on the e730145e04 snapshot including Chatbooks and PostgreSQL, and 174 passed with the outbox. Bandit is clean on flashcard_store.py and Ruff reports the same two existing diagnostics. The split manifest and its test remain unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Plain flashcard and chat searches use the Notes matching rules while operator queries retain the existing translation. SQLite upgrades all three search indexes from live rows once so deleted entries stay out after restart. Updated the API fingerprint for the revised /chat query description.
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
