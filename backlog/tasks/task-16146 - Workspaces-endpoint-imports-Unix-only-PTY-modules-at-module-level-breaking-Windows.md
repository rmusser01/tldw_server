---
id: TASK-16146
title: Workspaces endpoint imports Unix-only PTY modules at module level, breaking
  Windows
status: To Do
labels:
- windows
- workspaces
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since 22970eb0c5 (2026-12-04) tldw_Server_API/app/api/v1/endpoints/workspaces.py:2882 imports core/Workspaces/pty_terminal_manager.py at module level, and that module imports fcntl, pty and termios (lines 5, 7, 12), none of which exist on Windows. Any Windows import of the workspaces endpoint module raises ModuleNotFoundError: the Windows full-suite jobs fail collecting the chacha-content-persona shard (found in the 2026-12-09 dev burn-down plan review). Whether the API server itself starts on Windows has not been checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The workspaces endpoint module imports on Windows: PTY support is imported lazily or behind a platform check, and the PTY routes answer a clear unsupported-platform error there
- [ ] #2 tests/Workspaces/test_scratch_diff_pty_worktree_horizon3.py skips its PTY cases on Windows (for example pytest.importorskip('pty')) and the chacha-content-persona shard collects on windows-312 and windows-313-release
- [ ] #3 Record whether the API server started on Windows between 22970eb0c5 and the fix, and say so in the CHANGELOG if it did not
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
