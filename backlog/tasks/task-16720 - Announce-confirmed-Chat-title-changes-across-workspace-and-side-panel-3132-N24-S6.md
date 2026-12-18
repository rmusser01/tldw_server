---
id: TASK-16720
title: Announce confirmed Chat title changes across workspace and side panel (#3132
  N24 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Distinguish a saved Chat title from cancelled, stale or partial updates, and announce successful renames through the shared live region.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only acknowledge completed current renames
- [x] #2 Use a single localized success cue in the Chat header and side panel without duplicating warnings
- [x] #3 Test stale, failed and partial saves and verify the browser live region
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing title ownership checks and shared polite live region. An explicit successful hook result distinguishes a confirmed change from a skipped or superseded write.
Shared UI vitest run --maxWorkers=1 Header.character-mode.test.tsx useActiveChatTitle.authority-recovery.test.tsx Sidebar.tab-conversation-actions.test.tsx sidepanel-chat.open-server-chat-tabs.test.tsx reproduced missing cues and missing success results, then passed 102 tests twice in isolation. An earlier concurrent run timed out finding Export as JSON. The route line limits required extracting useSidepanelChatTitle and tightening the ceilings. Final frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and scoped tsc --noEmit -p /private/tmp/probe720b.json passed. Shared UI node --test scripts/check-chat-notes-copy.test.mjs passed 18 tests and node scripts/check-chat-notes-copy.mjs origin/dev passed. Playwright Chrome node /private/tmp/verify720.cjs at 390 and 1440px used the actual header and a delayed fixture database. Escape and pending updates were silent, completion added one polite entry and keyboard focus returned. Native screen reader listening remains untested, with steps in Docs/Development/Chat_Screen_Reader_Smoke.md. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce confirmed title changes once through the shared live region in the workspace and side panel. Preserve separate partial-save warnings and ignore superseded results.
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
