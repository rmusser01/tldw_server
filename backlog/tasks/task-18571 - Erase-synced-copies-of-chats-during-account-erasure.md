---
id: TASK-18571
title: Erase synced copies of chats during account erasure
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat erasure clears the chat database's sync_log but not Sync v2 envelopes, chat image blobs or the per-user Sync H4 store, which hold titles and full messages. No code removes chat envelopes today. See Docs/Design/chat-erasure-inventory.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Chat erasure removes or blanks the subject's synced chat text, and later syncs still work
- [ ] #2 A test puts a marker in each store, erases, and finds it in none, with another account's data untouched
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-18531 on 2026-12-28, because PR 6096 uses that number.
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
