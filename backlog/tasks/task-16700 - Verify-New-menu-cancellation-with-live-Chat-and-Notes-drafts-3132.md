---
id: TASK-16700
title: Verify New menu cancellation with live Chat and Notes drafts (#3132)
status: Done
labels:
- accessibility
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The existing trial walks through successful cross-page navigation. Exercise keyboard cancellation on the same page with real drafts and verify focus, temporary content, and note addresses survive.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Dismiss a temporary Chat reset via New on desktop and mobile. Keep the transcript, draft, trigger focus and navigation available.
- [x] #2 Cancel New note while editing and verify the existing draft and note address remain usable.
- [x] #3 Record Chromium evidence and run the relevant workspace and keyboard gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing editor focus helper and dialog lifecycle. Initial Chromium run reproduced missing editor focus after Stay on this note at 390 and 1440 px and a phone drawer Escape failure during menu dismissal. Both route tests reproduced the editor focus loss.
Route test stopped after the initial red, change and wait for dismissal produced expect(element).toHaveFocus() on Continue, sync later and then expected button to be null after 5s. Examined NotesEditorHeader stage2 animation completion and NotesManagerPage save-state-machine modal mocks. jsdom cannot complete CSS animations. Deliver the close events as in the header test and verify real keyboard dismissal in Chromium.
ADR required: no. Uses the shared drawer, modal lifecycle and Notes keyboard helpers. From apps/packages/ui, ./node_modules/.bin/vitest run Layout.shell-overrides.test.tsx NotesManagerPage.stage28.note-address.test.tsx useNotesKeyboardNavigation.ax03.test.tsx NotesManagerPage.save-state-machine.test.tsx ChatSidebar.coordinator.test.tsx MenuButton.test.tsx useClearChat.settings-navigation.test.tsx --maxWorkers=2 passed 154 tests in 8 files. From apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --timeout=120000 --retries=0 -g 'combined workspace trials|cancelling New' passed all 6 checks at 390 and 1440 px against a simulated API. node scripts/check-shared-hooks.mjs, node_modules/.bin/tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check passed. Participant trials remain pending. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the temporary chat and draft on cancellation. Escape from the closed New menu returns to the drawer opener. Wait for drawer dismissal before requesting a note and return focus to the same editor after Stay on this note.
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
