---
id: TASK-16168
title: 'GitHub #3132: Use the shared menu for WebUI Chat history actions'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared keyboard menu for saved Chat history rows. Open the row's named actions menu with the keyboard and put focus on the first action while retaining the existing row and history actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved chat row exposes a labeled menu, focuses its first action, returns focus on Escape or selection, and allows Tab to continue.
- [x] #2 Saved, archived, and trashed rows retain their current actions and availability, including nested Export options.
- [x] #3 Opening the actions menu does not select the chat, and the history list retains control of which row's menu is open.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing shared menu convention within the Chat sidebar governed by Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md.
Based on remote dev abf356d739. The keyboard regression reproduced a missing named menu. All 204 Chat sidebar and shared-menu tests passed across 14 suites. Chromium verified forward and reverse Tab, Escape, switching between row menus, and nested JSON export at 360 px and 900 px. The decorative submenu arrow is hidden from assistive technology so the visible action label is the accessible name. Scoped ESLint, the design scan, and git diff --check passed. Shared UI TypeScript reproduced the 32 existing diagnostics on dev. Bandit is inapplicable to this TypeScript change.
PR #4478. The real history menu test failed on d265eecb4c and in the combined draft trial because JSON was still exposed by the closing Markdown menu with pointer events disabled. Verified the exit state in a temporary repeat test. Re-query the item until it accepts pointer input, then click exactly once. Both formats and the exact callback order are still asserted. Waiting for DOM removal was unsuitable because the hidden item can remain mounted. All 12 repeat cycles and all 204 sidebar and shared menu tests passed. Scoped ESLint passed. No runtime or Python files changed. Bandit is inapplicable. ADR-151 still governs the same interaction.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Saved WebUI Chat history rows use the shared keyboard menu. It names each menu for its chat, focuses the first action, and returns focus to the trigger after dismissal when that row is present. History actions and Export use the existing callbacks and availability rules.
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
