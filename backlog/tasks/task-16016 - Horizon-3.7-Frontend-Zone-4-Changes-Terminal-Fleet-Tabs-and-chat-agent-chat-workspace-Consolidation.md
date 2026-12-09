---
id: TASK-16016
title: 'Horizon 3.7: Frontend Zone 4 Changes/Terminal/Fleet Tabs and /chat/agent +
  /chat-workspace Consolidation'
status: Done
labels:
- chat
- webui
- workspaces
- frontend
- horizon-3
dependencies:
- TASK-16015
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extend PlaygroundWorkbenchSlot with conditional Changes (diff/feedback/undo), Terminal (reusable xterm with ResizeObserver and User CLI badge), and Fleet (subagent tree, child spend, worktree apply/discard) tabs; add Workspace/Scratch switcher and Source Browser in /chat; redirect WebUI /chat/agent and /chat-workspace into /chat while preserving Extension Sidepanel /agent.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Zone 4 Changes/Terminal/Fleet tabs preserve state across tab switch/mobile drawer via D3 host
- [ ] #2 WebUI /chat/agent and /chat-workspace redirect cleanly into /chat and updated route-governance tests pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented AgentWorkbenchApiClient, Zone 4 WorkbenchChangesPanel (diffs/feedback/409 guarded undo), WorkbenchTerminalPanel (D3 persistent PTY + ResizeObserver + User CLI authority), WorkbenchFleetPanel (parallel subagent cancel + Unknown unpriced cost + worktree apply/discard), PlaygroundWorkspaceBindingBar (workspace/scratch + source staging), fixed ACPWorkspacePanel \r\n & ResizeObserver, extended PlaygroundWorkbenchSlot with conditional agent tabs + >=520px floor wide mode, consolidated WebUI /chat/agent & /chat-workspace into /chat, updated route-metadata/CommandPalette/smoke configs. Verified 30/30 Vitest and 0 ESLint errors.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
