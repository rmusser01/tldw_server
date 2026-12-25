---
id: TASK-16146
title: Workspaces endpoint imports Unix-only PTY modules at module level, breaking
  Windows
status: In Progress
labels:
- windows
- workspaces
- ci
references:
- https://github.com/rmusser01/tldw_server/pull/4572
- https://github.com/rmusser01/tldw_server/actions/runs/48850865218/job/150229351042
- Docs/ADR/050-native-chat-fork-storage-lifecycle.md
- CHANGELOG.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since 22970eb0c5 (2026-12-04) tldw_Server_API/app/api/v1/endpoints/workspaces.py:2882 imports core/Workspaces/pty_terminal_manager.py at module level, and that module imports fcntl, pty and termios (lines 5, 7, 12), none of which exist on Windows. Any Windows import of the workspaces endpoint module raises ModuleNotFoundError: the Windows full-suite jobs fail collecting the chacha-content-persona shard (found in the 2026-12-09 dev burn-down plan review). Whether the API server itself starts on Windows has not been checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The workspaces endpoint module imports on Windows: PTY support is imported lazily or behind a platform check, and the PTY routes answer a clear unsupported-platform error there
- [ ] #2 tests/Workspaces/test_scratch_diff_pty_worktree_horizon3.py skips its PTY cases on Windows (for example pytest.importorskip('pty')) and the chacha-content-persona shard collects on windows-312 and windows-313-release
- [x] #3 Record whether the API server started on Windows between 22970eb0c5 and the fix, and say so in the CHANGELOG if it did not
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: regress absence of POSIX PTY modules and authorized unavailable responses, keep existing POSIX behavior and only qualify actual process-spawning tests, then validate and dispatch exact-head full legacy CI. ADR required: no. This is compatibility for the existing POSIX-only host terminal, not a native Windows terminal or an authority change. The hosted Windows 3.12 trace shows the server app import itself fails with ModuleNotFoundError during router registration; the workspace close fence and administrator/opt-in controls remain unchanged.
The Dec 11 hosted Windows 3.12 trace proves import of app.main fails during workspace router registration on the prior head. CHANGELOG now records that startup regression. POSIX PTY imports are optional at package import, unsupported spawn is refused before filesystem/process setup, and authorized terminal requests receive a stable unavailable code after opt-in/admin and existing workspace checks. The unsupported WebSocket rejects before subscription because no terminal can exist; supported ownership checks are unchanged. Two real PTY spawn tests have independent POSIX prerequisites; worktree IDOR still runs on Windows. Local Python 3.12: 22 passed on native macOS and 19 passed in a server-import probe with PTY modules hidden (three genuine POSIX cases deselected in that probe only), both exit 0. Ruff and Bandit comparison found no new findings. Actual Windows-hosted qualification is pending.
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
