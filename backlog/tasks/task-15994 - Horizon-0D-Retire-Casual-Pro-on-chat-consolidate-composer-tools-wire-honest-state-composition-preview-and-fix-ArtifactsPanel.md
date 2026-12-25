---
id: TASK-15994
title: 'Horizon 0D: Retire Casual/Pro on /chat, consolidate composer tools, wire honest
  state/composition preview, and fix ArtifactsPanel'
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
Retire sidebar ModeToggle and isProMode branching on /chat (preserving Extension Sidepanel) via Message view + CHAT_DEVELOPER_TOOLS_SETTING, make Dictation 1-tap reachable in Composer footer, eliminate silent destructive chip clicks and +Tools scope leaks, wire useConversationContextComposition and single resolveChatPersistenceKind honesty, add MCP aria-pressed visuals, and fix ArtifactsPanel WebUI Data Tables routing, history switcher, and Temporary edit/Compare Continue guards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ChatSidebar omits ModeToggle; /chat derives density and developer controls from Message view and CHAT_DEVELOPER_TOOLS_SETTING while Extension Sidepanel keeps useUiModeStore intact
- [x] #2 Dictation is 1-tap reachable when Tools is closed, active context chips inspect on click with explicit dismiss, Request preview/Runtime status/MCP tool choice are honest, and ArtifactsPanel switches history & routes WebUI Data Tables to /data-tables
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Retired ModeToggle from ChatSidebar and Option/Sidebar (preserving Extension Sidepanel ModeToggle & useUiModeStore); added CHAT_DEVELOPER_TOOLS_SETTING and useChatDeveloperTools; removed useUiModeStore and rogue defaultInternetSearchOn mutation from PlaygroundForm; replaced display:none hover message actions with keyboard/touch-safe opacity transitions; made Dictation 1-tap reachable in Composer footer; made context chips inspect on click with explicit dismiss buttons; added scope pills to +Tools and CurrentChatModelSettings and renamed Model Playground link; wired useConversationContextComposition, resolveChatPersistenceKind, temporaryChatLocked, expanded runtime setting summaries, semantic runtime status color, sr-only idle stop/regenerate hints, model-missing hint, and aria-pressed MCP choice highlight; gated Compare onContinue via savedReplyActions; added upfront Temporary edit limitation messaging; fixed ArtifactsPanel WebUI /data-tables routing, history switcher, copy confirmation, touch targets, and calm footer buttons. Verified 15/15 Batch 0D tests, 62/62 (606/606) Sidepanel + ComposerToolbar + context-items suites, 11/12 Message/Playground suites (and 5/5 rail tests in Playground.cockpit-shell.test.tsx including 1024px mutual exclusion; 3 HistorySelectionReview tests hit pre-existing pnpm/bun dual-React workspace issue). Bandit skipped (TypeScript/CSS changes only).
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
