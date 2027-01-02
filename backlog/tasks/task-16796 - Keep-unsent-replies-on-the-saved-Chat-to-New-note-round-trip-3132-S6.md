---
id: TASK-16796
title: Keep unsent replies on the saved Chat to New note round trip (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An unsent reply belongs to the selected chat. Verify the New menu and browser history together in WebUI and the full-page Chrome extension, including a return to the prior conversation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Start in a saved chat, type an unsent reply and use the keyboard to open a blank New note. No Chat text should be inserted into Notes.
- [x] #2 Back restores the original chat address, transcript and editable draft. A different chat must not display it.
- [x] #3 Verify both clients in Chromium and record the checks and relevant frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify existing saved-chat ownership and navigation in the Notes and Chat layouts under ADR-142 and ADR-151.
Both hosts reached the blank Notes route but failed the keyboard handoff: expected Note title focused, received inactive. Trace the request and destination focus before changing product behavior.
A focus trace on the saved Chat route showed focus() on a disabled Note title at 8355ms, enabled at 8382ms, leaving focus on body. Back restored the draft and it was isolated from the other chat. Replace timer-based title focus after a new draft, Save and new, and Duplicate with a post-render focus request. Preserve existing owner and cancellation guards.
From apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 NotesManagerPage.stage1.editor-reliability NotesManagerPage.stage38.productivity-extensions NotesManagerPage.stage41.offline-drafting-sync NotesManagerPage.stage48.first-time-ux NotesManagerPage.save-state-machine passed 59 tests. From apps/tldw-frontend on localhost:18796, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'keeps saved item|combined workspace trials|NewMenu works independently' passed 5. From apps/extension, bun run build:chrome:prod and TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts --grep 'workspace trials|keeps saved item' --workers=1 --retries=0 passed 3. Extension compile, strict standalone tsc on workspace-history.ts, shared UI lint, strict TS project and ratchet, and full WebUI typecheck passed. Browser checks used a local fixture account. No Python changes for Bandit. Native listening and participant sessions remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Focus the new title when React commits the draft instead of using a timer that can run while the input is disabled. Confirm Back restores the two-line unsent reply only to the correct saved conversation in WebUI and packaged Chromium.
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
