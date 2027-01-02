---
id: TASK-16716
title: Announce Chat summary actions and preserve transcript focus (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give accessible feedback on summary changes without announcing hydrated history or dropping keyboard focus.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce applied and cleared summaries once per action
- [x] #2 Keep focus in the transcript on keyboard clear
- [x] #3 Cover silent hydration and verify in a browser
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared live announcer and focusable transcript without changing settings or storage.
In apps/packages/ui, vitest run --maxWorkers=1 CompactionPreviewModal.test.tsx PlaygroundChat.search.integration.test.tsx PlaygroundConversationInspector chat-notes-color-classes.guard.test.ts showed two failures before the fix and passed all 40 afterward. node --test scripts/check-chat-notes-copy.test.mjs passed 18 tests and node scripts/check-chat-notes-copy.mjs origin/dev passed. node /private/tmp/verify716.cjs exercised the real preview, timeline, clear feedback and shared live regions in Playwright Chrome at 320 and 1440 pixels for one and three messages. One live entry per action and log focus after clear passed. Native listening remains untested, with steps in Docs/Development/Chat_Screen_Reader_Smoke.md. Frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and scoped tsc --noEmit passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce local summary application and confirmed removal in the same conversation. Preserve transcript focus when clearing with the keyboard and keep restored summaries silent.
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
