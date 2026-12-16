---
id: TASK-16654
title: Use chat consistently in character history, Quick Chat and Compare (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the glossary for character chat history, navigation and related chat labels. Keep technical uses of session and thread intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Update both English catalogs, fallbacks and accessibility tests.
- [x] #2 Test the terminology rule and verify character chat behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing glossary and named rail section. The lint fixture and single-region assertion failed before implementation. node --test scripts/check-chat-notes-copy.test.mjs passed 15/15. node scripts/check-chat-notes-copy.mjs --all and origin/dev passed. All 36 changed English strings matched extension mirrors and preserved placeholders. bunx vitest run --maxWorkers=2 CharacterChatSessionsPanel CharacterControlsSheet PlaygroundContextRail Playground.cockpit-shell PlaygroundCompareCluster CostEstimation option-quick-chat-popout QuickChatHelperModal passed 172/172. Chromium component fixture at 390 and 1280 pixels verified one region, keyboard collapse and expand, accessible lists, pagination, resume and the Chat statistics tooltip with token totals. The server-backed Character Chat signoff journey was updated but not run. Shared hooks, strict tsc, scoped tsc, strict ratchet and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use chat for character history, Quick Chat, Compare and message cost totals. Keep a single named Character chats region and preserve technical uses of thread and session.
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
