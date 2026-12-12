---
id: TASK-16341
title: Match moodboard smart-rule note text with the notes search box rules
status: Done
labels:
- notes
- moodboards
- search
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/4711
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A moodboard smart rule's text query sent the whole text to SQLite FTS5 as one exact phrase and raw words to PostgreSQL to_tsquery, the pattern TASK-16338 removed from notes search: words had to be adjacent and in order, and punctuation reached tsquery syntax.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Smart-rule text uses sqlite_note_search_match / postgres_note_search_tsquery: words in any order, any form, the last as a prefix, quoted text exact
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
_build_moodboard_smart_rule_sql_parts uses the TASK-16338 builders. New test_b4_stage56 test covers word order, word forms, a typed prefix, and exact quoted phrases. test_b4_stage56.py + Notes_NEW/unit/test_notes_moodboard_db.py: 16 passed; Notes_NEW/integration/test_moodboards_api.py with graph/RAG regressions: 47 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moodboard smart-rule note text uses the TASK-16338 builders on both backends. Covered by a new test_b4_stage56 test (word order, word forms, typed prefix, exact quotes); moodboard DB and API tests pass; bandit shows no new findings in ChaChaNotes_DB.py.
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
