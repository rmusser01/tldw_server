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
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plain text in flashcard and chat search now follows the notes search-box rules (shared helpers moved to backends/fts_translator.py). Text with FTS operators passes through as before; uses_search_operators() decides. flashcards_fts, conversations_fts and messages_fts use porter unicode61; messages_fts and conversations_fts are rebuilt once from live rows when an existing database opens with the old tokenizer.
Verification: test_flashcard_chat_search_as_typed.py 27 passed (live PostgreSQL included). Broad run over 70 chat/flashcard/notes/FTS test files: everything passes except tests that fail the same way on a clean d27d76c485 checkout (test_conversation_source_incarnation x2, test_media_search_fts_fallback::test_result_only_fts_failure_recounts_literal_results, test_chacha_postgres_migration_v61, v77 persona companion x3, test_chacha_postgres_close_all_connections::test_an_mcp_tool_call_leaves_the_shared_content_pool_open) and sandbox EPERM errors that pass on rerun. Two tests updated for the new behaviour: the literal-retry test now uses an operator query FTS5 rejects ('cedar -maple'), and the PostgreSQL flashcard stub expects the prefix tsquery.
Ruff and Bandit: no new findings in any changed file (counts equal to HEAD). Docs: chat search query description in endpoints/chat.py updated. Known limit kept: on PostgreSQL, '-word' only negates at the start of the query (existing normalize_query behaviour).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Flashcard and chat search now match plain text as typed: every word in any order and word form, the last word as a prefix, quoted text exactly, on SQLite and PostgreSQL. FTS operator queries keep their meaning, and the chat indexes rebuild once with the stemming tokenizer.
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
