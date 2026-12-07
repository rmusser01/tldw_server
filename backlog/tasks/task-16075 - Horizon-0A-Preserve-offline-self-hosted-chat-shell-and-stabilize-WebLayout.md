---
id: TASK-16075
title: 'Horizon 0A: Preserve offline self-hosted /chat shell and stabilize WebLayout'
status: Done
labels:
- webui
- chat
- ux
dependencies:
- TASK-15990
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep ChatHeader and ChatSidebar mounted on /chat in self-hosted offline/unconfigured states (_app.tsx), stop WebLayout route-change sidebar collapse & HistorySelectionProvider remount, switch constrained routes to h-dvh, add prompt commands to web Command Palette, and deduplicate CurrentChatModelSettings on /chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Self-hosted unconfigured/offline /chat keeps ChatHeader and ChatSidebar mounted while /login, /setup, requiresLogin, and unauthenticated hosted sessions still hide shell nav
- [x] #2 WebLayout preserves chatSidebarCollapsed across route changes, mounts HistorySelectionProvider stably, uses h-dvh, and passes promptPaletteCommands to CommandPaletteHost
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Updated _app.tsx to keep ChatHeader and ChatSidebar mounted on /chat in self-hosted unconfigured/offline states while keeping shell hidden on /login, /setup, requiresLogin, and unauthenticated hosted sessions. Updated WebLayout.tsx to preserve chatSidebarCollapsed across route changes, stabilize HistorySelectionProvider via active prop in useHistorySelection.ts (zero shell remount + preserved ADR-049 controller lifetime), use h-dvh, wire usePromptPaletteCommands, lazy-load CurrentChatModelSettings, dispatch tldw:open-model-settings on /chat, memoize shellContextValue, and fix migration reload copy.
Renumbered from TASK-15991 to avoid collision with origin/dev TASK-15991.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Horizon 0A completed and verified with 5/5 Vitest suites (151/151 tests) passing: app-layout, app-providers.imports, WebLayout.chat-scroll-contract, Layout.command-palette.integration, OptionIndex.loader-focus.integration. No Python files touched (Bandit N/A).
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
