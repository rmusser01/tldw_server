---
id: TASK-16342
title: Fall back to substring matching when the notes index matches nothing
status: In Progress
labels:
- notes
- search
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/4711
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The stemmed notes index stores 'run' for 'running', so a half-typed word longer than its stem ('runni') matched nothing until finished; a PostgreSQL query of stopwords alone matched nothing too. PostgreSQL search fell back to a whole-string ILIKE only when a result page came back empty (so an empty later page could switch rules mid-list), and SQLite and tag-filtered search had no fallback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the index matches no live note for the text, search, tag-filtered search and both totals match every word (or quoted phrase) as a substring of the title or body, on SQLite and PostgreSQL
- [x] #2 The rule is chosen once per query (NoteStore.note_text_indexed), so every page and the total agree
- [x] #3 RAG's match_any search keeps its own fallback
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
note_search_substring_filter (every phrase as a LIKE/ILIKE substring, '_' escaped) and NoteStore.note_text_indexed (one LIMIT 1 index probe per query). search_notes (both backends), search_notes_with_keywords, count_notes_matching_keywords and count_notes_matching choose index or substrings once; PostgreSQL search_notes keeps its page-empty fallback only for match_any. Substring matches carry no rank, so they order by last_modified unless a sort is asked for. Ceiling (ponytail comment): substrings apply only when the index matches nothing at all; a companion unstemmed index would cover partial words alongside indexed hits. Verification on dev worktree: search relevance (SQLite + live Postgres) + test_chacha_postgres_fts.py: 73 passed; graph/moodboard/RAG regressions: 47 passed; Notes_NEW API search/tag/required-token tests: 42 passed + 1 setup error (pydantic schema at app startup) that passed on rerun. ruff and bandit: no new findings.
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
