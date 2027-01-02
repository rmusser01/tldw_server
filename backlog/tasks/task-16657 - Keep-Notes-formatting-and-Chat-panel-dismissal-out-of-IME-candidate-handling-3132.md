---
id: TASK-16657
title: Keep Notes formatting and Chat panel dismissal out of IME candidate handling
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply shared composition detection to Markdown editing and Chat overlay keyboard handlers so a candidate keystroke cannot change selected text or dismiss a panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Composing Ctrl or Cmd formatting chords preserve the Notes selection, with normal formatting available afterward.
- [x] #2 Both composition flags keep Chat overlays open on Escape and allow default candidate dismissal. Plain Escape retains close and focus behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Retains the existing layout in Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md and shortcut bindings. Nine targeted cases failed before the fix. bunx vitest run --maxWorkers=2 NotesManagerPage.stage3.toolbar-metrics Playground.thread-search.integration Playground.cockpit-rail-width Playground.cockpit-rail-restore PlaygroundToolsPopover.voice-availability PlaygroundWorkbenchSlot.test RolePlaySetupDrawer.identity passed 88/88. Rerunning both rail suites with ConversationContextPopover after adding nested picker assertions passed 34/34 (21 overlapping). Chromium mounted workbench and Notes formatting hook passed at 390 and 1280px. playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --workers=1 --retries=0 with grep keyboard readers and composing a search passed both cases across separate runs. Cold server launch timed out, then search navigation timed out compiling the config route. Warming both routes made search pass in 9.3s with the unchanged 60s test deadline. Simulated composition only, no OS input method. Shared hooks, strict tsc, strict ratchet, scoped tsc, copy lint and diff checks passed. No documentation or Python changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep IME keys with the editor, share search composition handling, and let users cancel a candidate without closing the surrounding panel. Retain normal Escape and focus return after composition.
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
