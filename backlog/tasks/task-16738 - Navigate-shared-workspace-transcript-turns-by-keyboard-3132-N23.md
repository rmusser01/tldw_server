---
id: TASK-16738
title: Navigate shared workspace transcript turns by keyboard (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Separate history actions from chat turns. Reuse shared transcript navigation and speaker labels while preserving capped history and scroll anchoring.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Navigate turns from the named log with Alt+Arrow keys.
- [x] #2 Provide speaker, time and position while keeping history controls outside the log.
- [x] #3 Verify keyboard behavior, history and responsive rendering.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing ChatTranscriptLog and ChatTranscriptTurn components, retaining the shared pane's own answer feedback and history scroll management.
Red test found history pagination inside the log. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 SharedResearchWorkspace. SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 46 tests in seven files. ./node_modules/.bin/vitest run chat-notes-color-classes.guard.test.ts passed 24 tests. node /private/tmp/check738.cjs checked Alt+Arrow navigation, citation activation and overflow with synthetic data and a stubbed model selector in Chromium for both clients at 280px touch and 360/900px desktop. Six passed. Shared UI lint, strict tsc, strict ratchet and git diff --check passed. No Python for Bandit or separate docs required. No live server or native screen-reader listening check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared keyboard log and turn labels in shared workspace chat. Keep history controls separate, let the status region announce answers, and avoid scrolling away from a focused turn.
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
