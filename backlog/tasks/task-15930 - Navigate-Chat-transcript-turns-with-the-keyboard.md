---
id: TASK-15930
title: Navigate Chat transcript turns with the keyboard
status: Done
labels:
- frontend
- accessibility
- chat
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the Alt+Up and Alt+Down navigation slice from GitHub #3132 (N23). Let users move focus through the main Chat timeline, including when it is windowed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From the main Chat transcript, Alt+Up and Alt+Down move focus in turn order without wrapping.
- [x] #2 Navigation mounts offscreen turns in long conversations and respects focus changes and inline editors.
- [x] #3 Chat shortcut help explains where the keys work, and tests cover ordered movement and virtualization.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: Add failing coverage for turn focus, then reuse the current windowed timeline reveal path and list the keys in Page Help. ADR required: no. The shortcut uses existing Chat blocks, focus treatment, and virtualization without defining a new cross-app convention.
Verified on remote dev at 13f7874214 with the frozen frontend lockfile. The 91 focused Vitest tests passed. Chromium traversed a real 260-turn window with visible keyboard focus, preserved an inline draft and allowed normal Tab exit. Scoped ESLint, WebUI typecheck, locale generator parity, and git diff checks passed. Bandit completed with zero Python files in the touched scope. The shared UI typecheck reported the same six test diagnostics as an untouched checkout of the exact base. Review reproduced the streaming focus race before the fix and confirmed that replacing the target turn cancels the move.
Renumbered the Chat transcript navigation task when combining the unpublished changes because dev already uses TASK-15903.
Combined PR review added single-message article focus in both mounted and virtualized paths. A connected regression confirms that Alt+Up preserves the focused reply’s role, position and recorded model. Compare keeps grouped keyboard focus.
Combined review PR: https://github.com/rmusser01/tldw_server/pull/3994
2026-12-13 #3994 review against #4332 at 19b61073ec. The side-panel keyboard handler now supports Alt+Up and Alt+Down, but Page Help hid that shortcut. The side-panel case failed first while the full-app case passed. Listed the existing shortcut once in the shared Chat group. Verified 332 tests in 14 shared UI suites, 37 tests under WebUI and frontend TypeScript. ESLint found no errors across 32 files and no additional warnings on the two edited files. No Python changes for Bandit. No new ADR needed after checking Docs/ADR/README.md. Help describes existing behavior and leaves routing, handlers and focus management unchanged. Tests used a simulated DOM. No new native extension run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added Alt+Up and Alt+Down to the main Chat timeline and documented the shortcuts in Page Help. Navigation uses the visible turn order and keeps each Compare group together. The windowed reveal preserves pending focus while text streams for the same turn.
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
