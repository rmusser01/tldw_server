---
id: TASK-17891
title: Repair old SQLite chats without an assistant type and survive damaged message
  metadata
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two product problems found by tests that fail on dev 3a22716db85. (1) Reopening a current SQLite chat database no longer repairs conversations that have a character but no assistant type or id; PostgreSQL still does (test_workspace_chat_startup_repair, 6 cases). (2) Retrying a failed chat turn returns a 500 when the saved message metadata is not valid JSON (test_persona_backed_chat_conversations, invalid-json case).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reopening a SQLite database repairs those conversations without changing accepted Workspace chats
- [ ] #2 Retrying a turn with damaged metadata succeeds, or returns a clear non-500 error by decision
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
