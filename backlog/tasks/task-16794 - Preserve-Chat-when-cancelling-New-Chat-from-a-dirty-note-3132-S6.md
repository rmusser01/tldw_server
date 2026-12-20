---
id: TASK-16794
title: Preserve Chat when cancelling New Chat from a dirty note (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace New menu resets Chat before the Notes route guard resolves. Keep the existing conversation until leaving Notes is approved.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce cancellation after a failed Notes write and verify both drafts and the address survive.
- [x] #2 Use existing Notes save and discard handling before resetting Chat and retain successful navigation.
- [x] #3 Verify phone and desktop behavior, relevant unit tests and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Keep the existing Notes leave guard and Chat reset behavior under ADR-142 and ADR-151. Defer destructive effects until the guard approves the transition.
At 390 and 1440 px the transcript changed from [Keep this conversation] to [] after Stay. A page-only provider missed the persistent sidebar. Scope the guarded action to the root layout in both clients. The route identity test expects literal single-line NotesManagerPage syntax, already incompatible with the shared route view-mode props. Verify the same required bindings independent of formatting.
From apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 useClearChat.settings-navigation route-leave-guard.test NotesManagerPage.save-state-machine useNotesEditorState.save-machine ChatSidebar.coordinator option-notes-route-identity passed 156. From apps/tldw-frontend, node_modules/.bin/vitest run __tests__/navigation/route-leave-guard.next-shim.test.tsx passed 3. On localhost:18794, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'New Chat waits for the note save|cancelling New|combined workspace trials' passed 9. From apps/extension, bun run build:chrome:prod and TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --grep 'workspace trials' --workers=1 --retries=0 passed 1. Shared lint passed 7037 files with the existing Layout.tsx immutability suppression unchanged. Strict TS, strict ratchet and full WebUI typecheck passed. No Python changes for Bandit. Native listening and participant trials remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wait for the Notes leave decision before clearing Chat. Recheck the chat source and held destination, preserve the transcript and restore editor focus on cancellation, and reset once after an approved save.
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
