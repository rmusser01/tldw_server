---
id: TASK-16339
title: Update the stale PostgreSQL flashcard tag test double
status: In Progress
labels:
- flashcards
- tests
references:
- https://github.com/rmusser01/tldw_server/pull/4711
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_set_flashcard_tags_postgres_uses_on_conflict fails on dev: its fake transaction() lacks the keyword-only preserve_existing argument, and its fake connection still answers the pre-lock SELECT shapes (SELECT id FROM flashcards, SELECT id, deleted FROM chacha_keywords) instead of the current SELECT id, version and SELECT id, keyword, deleted ... FOR UPDATE.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test double matches CharactersRAGDB.transaction and the current tag-sync queries
- [x] #2 The test still proves PostgreSQL tag links insert with ON CONFLICT DO NOTHING
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
On dev the test failed with TypeError (fake_transaction() got an unexpected keyword argument 'preserve_existing'). The fake now takes the real keyword-only signature, answers SELECT id, version FROM flashcards (update_flashcard's lock read) and SELECT id, keyword, deleted FROM chacha_keywords ... FOR UPDATE (_flashcard_owned_keyword), keeping its (client_id, tag) parameter assertion. The insert assertions are unchanged. DB_Management/test_chacha_postgres_fts.py: 41 passed.
Widened the double to the flashcard branch's shapes too (SELECT id, version, deleted via _lock_flashcard; SELECT id, deleted FROM chacha_keywords), so it survives that work landing on dev. test_chacha_postgres_fts.py: 41 passed on dev and on feat/notes-ux-remediation-adr-142.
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
