---
id: TASK-16338
title: Match notes search words in any order, any form, and as typed
status: Done
labels:
- notes
- search
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/4711
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The /notes search box sent the whole query to SQLite FTS5 as one exact phrase, so 'videogame n' found nothing for 'videogame notes': the trailing partial word had to equal a whole token. Words also had to be adjacent and in order, word forms did not match (no stemming), quotes the WebUI documents for phrases were escaped away, and on PostgreSQL raw words reached to_tsquery and the total ignored the ILIKE fallback search uses (results 1, total 0).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A partial last word matches as a prefix on SQLite and PostgreSQL ('videogame n' finds 'videogame notes')
- [x] #2 Every unquoted word must appear, in any order; quoted text stays an exact phrase
- [x] #3 SQLite notes_fts uses the porter tokenizer; existing databases rebuild it once on open from live notes only, in one transaction
- [x] #4 Results, totals, tag-filtered search and snippets use one shared query parser on both backends
- [x] #5 PostgreSQL count_notes_matching falls back to substring matching exactly as search_notes does
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Root cause: note_store.search_notes (and count, tag-filtered search/count, snippets) wrapped the whole query as one FTS5 phrase '"videogame n"'; FTS5 phrases match whole tokens, so a partial last word never matched. Fix: note_search_phrases() splits like the WebUI (useRevealFirstSearchHit.ts: quoted phrase or bare chunk), keeps only \w+ words so input never reaches MATCH/tsquery syntax, and renders sqlite_note_search_match / postgres_note_search_tsquery; all nine call sites use them. SQLite notes_fts gains tokenize='porter unicode61'; _ensure_notes_fts_sqlite (was _ensure_notes_fts_triggers_sqlite) rebuilds a drifted table once, from live notes only (FTS5 'rebuild' would index soft-deleted notes the triggers keep out), inside one transaction. Known ceiling: a half-typed word longer than its stem (runni for running) misses until finished.
Verification on dev worktree (Python 3.12): ChaChaNotesDB/test_note_search_relevance.py, test_note_search_relevance_postgres.py (live Postgres), DB_Management/test_chacha_postgres_fts.py, Notes_Graph/unit/test_suggestion_retrieval.py (FTS contract), test_b4_stage56.py (moodboard notes_fts), RAG_NEW/unit/test_notes_include_list_relevance.py: 99 passed. Notes_NEW integration search/tag/required-token API tests: 43 passed. Full Notes_Graph suite on the feature branch: 1578 passed; its 1 failure and 2 errors were sandbox PermissionErrors and passed on rerun. ruff: no new findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes search, totals, tag-filtered search and snippets share one query parser (note_search_phrases): every word in any order, the last as a prefix, quoted text exact. SQLite notes_fts uses porter unicode61, and existing databases rebuild the index from live notes once on open. PostgreSQL totals agree with the page. Verified in PR #4711 on Python 3.12 against SQLite and live PostgreSQL, with the graph FTS contract, RAG notes and Notes API tests; ruff and bandit show no new findings. Known limit: see TASK-16342.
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
