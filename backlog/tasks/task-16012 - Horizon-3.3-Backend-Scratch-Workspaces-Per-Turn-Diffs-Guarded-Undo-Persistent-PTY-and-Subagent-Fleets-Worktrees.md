---
id: TASK-16012
title: 'Horizon 3.3: Backend Scratch Workspaces, Per-Turn Diffs/Guarded Undo, Persistent
  PTY, and Subagent Fleets/Worktrees'
status: Done
labels:
- chat
- workspaces
- pty
- fleets
- backend
- horizon-3
dependencies:
- TASK-16011
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement W01-W08 and A12-A14 backend services in orchestration.db v5 and workspaces/agent-orchestration endpoints: private scratch workspace, file read/search bridge, per-turn diff snapshots with sha256-guarded undo, persistent reattachable PTY with User-CLI vs Agent-Shell isolation, async subagent fleet supervisor with auto-wake mailbox, and survivor Git worktree apply/discard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Scratch isolation and promotion, sha256-guarded undo 409 conflict, persistent PTY reconnect replay and User-CLI isolation, survivor worktree apply/discard, and fleet parent/child approval isolation pass pytest
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Orchestration_DB v5 tables, ScratchWorkspaceService, TurnDiffService (sha256-guarded undo + anchored feedback), PTYSessionManager (detach-safe replay + user_cli isolation), SubagentWorktreeService (survivor worktrees + dirty/base guards), FleetSupervisorService (concurrency/budget/consent isolation + single-delivery supervisor mailbox), and REST/WS endpoints. Verified 58/58 pytest passed and Bandit 0 issues.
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
