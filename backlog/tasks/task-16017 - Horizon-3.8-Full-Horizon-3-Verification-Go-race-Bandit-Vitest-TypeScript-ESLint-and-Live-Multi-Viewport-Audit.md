---
id: TASK-16017
title: 'Horizon 3.8: Full Horizon 3 Verification, Go race, Bandit, Vitest, TypeScript,
  ESLint, and Live Multi-Viewport Audit'
status: Done
labels:
- chat
- webui
- verification
- horizon-3
dependencies:
- TASK-16016
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Execute fresh end-to-end Horizon 3 verification gates (go test -race, pytest, Bandit, ChaChaNotes_DB schema lock, Vitest + Sidepanel regression, tsc, ESLint, backlog-py normalize) and live multi-viewport Light/Dark browser audit across /chat, /chat?mode=agent, redirects, and /acp-playground.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All automated Go, Python, Bandit, Vitest, TypeScript, ESLint, and backlog checks pass fresh with zero ChaChaNotes_DB schema drift
- [ ] #2 Live multi-viewport Light/Dark audit confirms zero horizontal overflow, >=520px center at 1024px, working redirects, and zero console errors
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Full-stack UAT on PR #4395 caught 8 real regressions to fix before re-arming: (1) PersonalContextInspectorSection common:loading object i18n crash, (2) ServerChatList common:undo object i18n crash, (3) Playground common:error object i18n key, (4) Playground hydrateCanvasFromDexie optional-call guard, (5) ChatSidebar nav landmark + historyLandmarkLabel restoration, (6) ComposerToolbar textControl tokens & shortHidden AX-04 dictation collapse, (7) WebLayout cancelable openModelSettings fallback, (8) _app.tsx BrowserExecutionHost public-auth-route gate & app-layout.test.tsx dynamic mock.
Fixed all 8 PR #4395 UAT regressions and verified: Vitest 9/9 files (246/246 tests: app-layout 86/86, Layout.command-palette, WebLayout.chat-scroll-contract 58/58, ChatSidebar.coordinator, ComposerToolbar 44/44, horizon0c/0d, token guards), PersonalContextInspectorSection 2/2 (real en/common.json loading test), tsc --noEmit 0 errors, scoped ESLint 0 errors.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified all Horizon 3 gates fresh after final edits: Go -race -count=1 ./... (0 races, 0 failures), 153/153 Horizon 3 backend pytest, 92/92 H3.4+skills pytest, Bandit 0 issues across all 21 touched Python files, ChaChaNotes_DB.py untouched (v85/v90), 37/37 H3 + governance Vitest + 9/9 chat-workspace registry + 57/57 (490 tests) Sidepanel regression, tsc --noEmit 0 errors, scoped ESLint 0 errors, backlog-py normalize --check exit 0, and live multi-viewport Light/Dark verification (1440x900 calm default + /chat/agent & /chat-workspace redirects + Inspect/Changes/Terminal/Fleet tabs + 1024x768 616px >=520px floor + 390x844 0px overflow).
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
