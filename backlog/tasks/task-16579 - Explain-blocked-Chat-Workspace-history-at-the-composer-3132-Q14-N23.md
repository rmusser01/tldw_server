---
id: TASK-16579
title: Explain blocked Chat Workspace history at the composer (#3132 Q14 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make history recovery available even when the inspector is hidden and avoid passing diagnostics to the status rail.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reuse safe load recovery in published state and associate actionable history and send guidance with the composer.
- [x] #2 Preserve checkpoint review and draft ownership, disable sending until ready, and clear stale descriptions after recovery. Test in Chrome and Vitest.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing chat history recovery helper, status rail and native accessible descriptions. The initial focused run failed 11 assertions. bunx vitest run --maxWorkers=2 MacroRunDetailDrawer MacroStatusCard PlaygroundMessageMacroAddon server-error-message ChatWorkspace InspectorRail WorkspaceStatusStrip chat-macros Message.error-recovery Message.heading-offset PlaygroundUserMessage ChatWorkspaceConsole QuickChatTranscript PlaygroundSelectionSideChat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 635 tests across 32 files. Playwright Chrome node /private/tmp/work579/browser.cjs passed at 320, 375, 768 and 1280 pixels. Verified the browser accessibility tree, field focus, draft, guidance, send eligibility and viewport width with simulated loader state. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and six script tests, and diff checks passed. Bandit inapplicable to frontend files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The composer now explains why sending is blocked while history loads or requires recovery. It exposes the guidance as an accessible description, keeps the draft and removes the description when ready. The inspector uses the same safe history guidance.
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
