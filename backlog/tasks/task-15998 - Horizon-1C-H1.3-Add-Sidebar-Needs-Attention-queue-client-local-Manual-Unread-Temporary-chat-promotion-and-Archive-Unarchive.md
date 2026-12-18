---
id: TASK-15998
title: 'Horizon 1C (H1.3): Add Sidebar Needs Attention queue, client-local Manual
  Unread, Temporary chat promotion, and Archive/Unarchive'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15990
- TASK-15995
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement Horizon 1 Slice H1.3 (C04-C06, A04): pinned collapsible Needs Attention / Active Runs section at top of ChatSidebar with unified priority projection (Needs approval > Blocked/Failed > Running > Unseen result > Manual unread); client-local Mark as unread persisted outside Sync v2 clearing only its captured revision on deliberate visit; atomic Save chat promotion CTA for populated Temporary chats in ChatHeader/Inspector; and distinct Archive / Unarchive row action with undo toast and Archived filter pill in ChatSidebar.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 ChatSidebar renders pinned Needs Attention / Active Runs when non-empty and supports local-only Mark as unread excluded from Sync v2
- [ ] #2 Populated Temporary chats expose Save chat promotion and server chats support Archive/Unarchive with Archived filter distinct from Trash
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Slice H1.3: client-local chat-attention store (localStorage only, excluded from Sync v2) with priority projection (needs_approval > blocked_failed > running > unseen_result > manual_unread) and revision-scoped clear on deliberate visit; pinned NeedsAttentionSection in ChatSidebar; distinct Archive/Unarchive with undo toast and Archived filter in ServerChatList/ServerChatRow (note: server-side durable archived column deferred to dedicated ChaChaNotes_DB migration to preserve v85/v90 schema locks); atomic Save chat promotion for populated Temporary chats in ChatHeader/Header/usePlaygroundPersistence; 7 Vitest suites (81/81 tests) passing.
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
