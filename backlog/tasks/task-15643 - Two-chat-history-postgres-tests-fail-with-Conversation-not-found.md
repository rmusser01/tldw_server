---
id: TASK-15643
title: Two chat history [postgres] tests fail with Conversation not found
status: Done
labels:
- bug
- chat
- postgres
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-13950.25 Task 1 baselining the chat-executors gate at dev ed7a55b606 against Docker postgres:18 (TLDW_TEST_POSTGRES_REQUIRED=1). Both fail the same way: message_store._lock_history_owner raises NotFoundError "Conversation not found." from add_message, which the test calls with a conversation id it just created. Tests: tldw_Server_API/tests/DB_Management/test_chat_retry_system_messages.py::test_retry_context_does_not_expose_another_owners_instructions[postgres] and tldw_Server_API/tests/DB_Management/test_chat_queued_resume_history.py::test_foreign_conversation_is_not_used_as_history_evidence[postgres]. The sqlite variants pass. The chat-executors job deselects both until this is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both [postgres] tests pass under postgres:18 and are removed from CHAT_EXECUTORS_GATE_DESELECT
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Docs/superpowers/plans/2026-12-10-chat-executor-followups.md. ADR required: no; preserve production owner isolation and the existing CI gate. dev commit 9231dbad59 already seeds the other owner's test records through their store. SQLite: 44 passed. CI contracts: 147 passed. PostgreSQL fixture setup was unavailable and Docker did not respond; preserve both deselections until the PostgreSQL cases pass.
PostgreSQL 18 checkpoint diagnostic (https://github.com/rmusser01/tldw_server/actions/runs/48643577181): both history owner-isolation cases ran with zero skips. Removed both exclusions from the workflow and classifier; 341 CI contract/classifier tests passed and Bandit reported no findings for path_classifier.py. Existing unrelated streaming exclusion retained. PR: https://github.com/rmusser01/tldw_server/pull/4480.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Re-enabled both PostgreSQL chat history owner-isolation tests in chat-executors after confirming the existing dev fix on PostgreSQL 18.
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
