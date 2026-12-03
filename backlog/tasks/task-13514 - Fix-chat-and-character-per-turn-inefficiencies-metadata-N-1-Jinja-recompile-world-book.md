---
id: TASK-13514
title: Fix chat and character per-turn inefficiencies (metadata N+1, Jinja recompile,
  world book)
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 2. Plan: Docs/Plans/2026-10-06-perf-batch-2-chat-turn-path-implementation-plan.md. Batch message-metadata fetch + hoist per-call DDL (chat_service.py:4251, ChaChaNotes_DB.py:25451); Jinja template cache + identity short-circuit (chat_service.py:4771); default-character cache; token estimate computed once; overlap-trim hashing; moderation post-boundary only; bounded continuation walk; WorldBookService reuse + entry cache; character tail window + alias cache; streamed tool-args list buffer (streaming_utils.py:1460).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Progress (in progress, not done): Stage 1 complete+reviewed (69f006e + write-heal fix ce3dc50; bench 602->6 statements/100 msgs, DDL 100->0; images N+1 also fixed via new get_message_images_map; write-path self-heal preserves auto-create contract). Stages 2+7 complete+reviewed (6b50aa4: lru_cached sandbox template compile + identity short-circuit; streamed tool-args list-buffer; 14 unit-fake regressions fixed via hasattr fallback). Stages 3+4: TDD-red tests staged only (implementation pending; subagent inactivity timeouts on this loaded machine). Stages 5+6 not started. SDD ledger: .superpowers/sdd/2026-10-06-perf-batch-2-chat-turn-path-implementation-plan/progress.md
Stage 4: _msg_sig payloads now hash to 16-byte blake2b digests (_hash_message_signature); overlap boundary computed by _find_history_tail_overlap (single KMP scan over reversed digest lists, exact parity with legacy (k,i) slice enumeration) and _longest_request_prefix_in_history for the lagging-client prefix fallback. moderate_input_messages gained chat_db/loop params and moderates only messages past the resend boundary (_moderation_resend_boundary); no boundary or no chat_db => moderate all (safe fallback). Endpoint passes chat_db+current_loop. Verified: tests/Chat/test_overlap_trim_and_moderation.py 5/5 (incl. 200-case randomized parity), tests/Chat/unit/test_chat_history_and_streaming.py 61/61; Bandit 0 findings on chat_service.py (/tmp/bandit_b2s4.json).
Stages 5+6 complete (TASK-13514): world_book_prompt_context.py gained get_shared_world_book_service (weakref registry keyed on DB) so build_world_book_prompt_context reuses one WorldBookService/entry-cache across turns; scan text now built right-to-left bounded by window_chars (parity proven by 300-case randomized test). world_book_manager.py process_context validates _entry_cache against the book's last_modified via _entry_cache_stamps (unrecorded stamp = trust, preserving externally seeded caches); _invalidate_cache resets stamps. character_chat.py: CONTEXT_WINDOW_MESSAGES=400; _load_recent_conversation_window fetches newest rows DESC then reverses (one query, limit<=400); _cached_additional_char_aliases memoizes alias inference per (conversation, character, char name, user name, window len+last msg id) in a WeakKeyDictionary keyed on db. Verified: test_world_book_service_reuse.py + test_alias_and_history_window.py 7/7; Character_Chat -k 'world_book or alias or window or prompt_context' 57 passed/3 skipped (0 failed); adjacent prompt-context/character-chat-lib/unit suites 128 passed; Bandit 0 findings (/tmp/bandit_b2s56.json).
ADR assessment (Stages 5+6): No new ADR required — localized per-turn performance remediation (caching, bounded windows) within the existing Character_Chat architecture; no new or changed durable architecture rule.
Stage 5 review fix: process_context entry-cache stamps now validated against FRESH last_modified read directly from world_books (new _fresh_book_last_modified_stamps batched single-column probe bypassing _book_cache, executed via db.execute_query read_only); invalidation test no longer pops _book_cache manually (direct DB edit invalidates on its own); dead book_id reassignment removed; _book_cache row popped alongside entries on stamp mismatch. Re-verified: 7/7 new tests, selector 57 passed/3 skipped/0 failed, adjacent 128 passed, Bandit 0 (/tmp/bandit_b2s56.json).
All 7 stages complete in worktree codex/backend-perf-remediation-20261006: S1 69f006e+ce3dc50 (bench 602->6 stmts/100 msgs, DDL 100->0; images N+1 fix; write-path self-heal), S2+S7 6b50aa4 (template cache+identity short-circuit; streamed tool-args list buffer), S3 6f313a5 (default-character cache, single token estimate, bounded continuation walk), S4 aba3432 (blake2b signature hashing + KMP single-scan boundary, post-boundary moderation with safe fallback), S5+S6 fae141c+e86e052 (shared WorldBookService per db with fresh-stamp invalidation, tail scan window, 400-message turn window, alias cache). Reviews: all Approved; 2 fix rounds (write-path heal; fresh-stamp validation) both re-reviewed all-addressed. Suites: Chat unit 61, new stage tests 30+, Character_Chat selector 57, adjacent 128, bandit 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 2 landed: every chat/character turn cost is now independent of conversation length — history assembly O(1) queries, one Jinja compile per template source, one default-character lookup per instance, one token estimate per request, O(n+m) overlap trim, shared world-book service with correct invalidation, 400-message turn window. Measured: chat history 602 -> 6 statements per 100-message load.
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
