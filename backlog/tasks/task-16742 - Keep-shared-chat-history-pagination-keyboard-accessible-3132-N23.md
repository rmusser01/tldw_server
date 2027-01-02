---
id: TASK-16742
title: Keep shared chat history pagination keyboard accessible (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep keyboard focus on retry after a failed history fetch and provide a useful reading target when the page arrives, without stealing focus or reusing a failed scroll anchor.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve the focused history action on failure and prevent duplicate requests.
- [x] #2 Support keyboard handoff for newly fetched, capped and final history pages.
- [x] #3 Preserve the reading position and respect focus changes during a pending request.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Keep pagination in the existing shared pane and preserve the established scroll anchoring and history limit.
Red tests caught lost retry and capped-page focus, missing busy feedback and a delayed focus change after blur. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 119 tests. node /private/tmp/check742.cjs passed six Chromium cases with the real shared chat layout, synthetic delayed controller and surrounding panel stubs. Tested repeated Enter and retry in both client styles at 280 touch, 360 and 900px, covering final-page focus, moving away and capped history. Shared UI lint, strict tsc and ratchet, scoped UI tsc and git diff --cached --check passed. No Python for Bandit or separate docs needed. No live server or native listening check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the history button focused across failures, prevent duplicate requests and focus the previous page boundary or the local reveal control. Drop pending scroll and focus changes if the reader moves away.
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
