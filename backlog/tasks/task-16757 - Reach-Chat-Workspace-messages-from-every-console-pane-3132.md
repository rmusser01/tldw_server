---
id: TASK-16757
title: Reach Chat Workspace messages from every console pane (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared transcript navigation to skip the sources rail and reveal a hidden Chat pane before moving focus to its messages.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer Skip to messages only for a populated transcript
- [x] #2 Reveal Chat before focusing it from Sources or Inspector on narrow screens
- [x] #3 Verify keyboard navigation and target cleanup across workspace changes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing ChatTranscriptNavigation and mounted skip target used by Research Workspace.
Vitest run --maxWorkers=2 WorkspaceChatPanel ChatWorkspaceConsole ChatWorkspacePage ChatTranscriptNavigation passed 205 tests. Playwright Chromium console fixture with synthetic macro messages passed at 320 and 1440 px under WebUI and extension styles. Verified Tab to skip, Enter from hidden Chat, Alt+Down through both turns, and removal on change to an empty workspace. Scoped UI TypeScript, frontend strict TypeScript, strict ratchet, shared lint and diff checks passed. No native screen reader listening check. UI only, Bandit and documentation changes inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Register populated Chat Workspace logs with the shared skip link and reveal Chat before moving focus from Sources or Inspector.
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
