---
id: TASK-16663
title: Apply the Chat and Notes control scale to navigation links and disclosures
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared lint checks button corners and sizing but skips routed actions, anchors and native disclosure controls. Known examples include Open in Research and the Chat model playground action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Detect off-scale action link and summary corners and heights while respecting aliased imports and unrelated components.
- [x] #2 Chat and Notes pass the expanded type and control guard for both clients.
- [x] #3 Navigation and disclosure behavior remain intact with keyboard focus and narrow layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing static check to known navigation and disclosure controls. The regression fixture initially missed all five violations, then the expanded guard flagged 17 corners. bunx vitest run --maxWorkers=1 chat-notes-color-classes.guard.test.ts drift-rules.test drift-report.test drift-cli.test drift-tokens.test HeaderShortcuts.test ChatWorkspacePage.test BuddyShellPopover.test MessageSource.integration MessageSource.transparency AttachedResearchContextChip PlaygroundToolsPopover.voice-availability PlaygroundRuntimeInspector.first-slice PlaygroundComposerNotices.first-run Message.loaded-server-chat-knowledge.integration passed 436 tests in 15 files. The initial parallel run timed out waiting for lazy Page Help. All 38 header tests passed separately and in the serial suite. Chromium at 320 and 1280px with both client themes verified 8px corners, navigation and disclosure using PrimaryToolbar, AttachedResearchContextChip, extracted skip link and summary markup. Shared hooks, strict and scoped TypeScript, ratchet, copy lint and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check native anchors, summary controls and imported navigation links for off-scale sizes. Align 17 corners with the shared 8px radius.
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
