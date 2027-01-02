---
id: TASK-18532
title: Erase chat text from per-user stores outside the chat database
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat workflows, slides, saved videos, data tables, research and scheduled questions, personalization, speech history, chatbook exports and RAG files can keep chat text after chat erasure. See Docs/Design/chat-erasure-inventory.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each store is erased with chats, or given its own erasure category, or has a documented reason to stay
- [ ] #2 A test puts a marker in each store, erases, and finds it in none, with another account's data untouched
- [ ] #3 Remainders inside the chat database are handled or accepted: extracted facts whose chat was deleted earlier, legacy_semantic memories, words that auto-tagging took from messages, old cluster topics on PostgreSQL, and files of erased forks
- [ ] #4 Workspace erasure without chat erasure handles or accepts three remainders of persona memories: turns of persistent personas, which name no session; those of sessions whose workspace chat was deleted earlier; and replies in persona-backed chats with read_write memory, which name neither session nor chat
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-28: replies in persona-backed chats are stored by _persist_persona_chat_reply_if_enabled (Chat/completion_persona.py). Setting source_conversation_id there would let workspace erasure find them. Check two effects first: native_fork_projection.py treats memories with a source chat differently, and the foreign key rejects a chat that was not saved. These rows exist only when the memory write mode is not legacy_only.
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
