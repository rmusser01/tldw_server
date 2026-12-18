---
id: TASK-16746
title: Enforce Chat control and typography scales across shared workspace sources
  and previews (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Cover the full shared workspace with both client design guards, size touch and desktop targets, and prevent source controls or long preview content from being clipped.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guard all shared workspace components against undefined theme colors and type and control drift.
- [x] #2 Use consistent desktop and touch targets, ensuring source pagination remains reachable on short screens.
- [x] #3 Verify responsive source filtering, preview wrapping and keyboard navigation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Expand the existing two-client design guard and use shared Chat typography, target sizes and focus styles.
Expanded guard found 19 scale violations before fixes. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test TableBlock.semantics.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 146 tests in ten files. node /private/tmp/check746.cjs used a temporary Chromium fixture with real workspace layout, sources and drawer, stubbed controller and chat pane, and styles from each client. Fixed 31px desktop All target after initial check. Six passed at 280x360 touch, 390x844 touch and 1024x650 desktop, including 44/40px minimum source targets, filtering, keyboard pagination and a scrollable 500-character title. Shared UI lint, strict tsc and ratchet, scoped UI tsc and git diff --check passed. No Python for Bandit or separate docs needed. No live server or native speech test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cover the full shared Research Workspace with Chat design guards. Apply shared control sizes and typography, wrap filter controls, and keep source pages and preview content reachable on short screens.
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
