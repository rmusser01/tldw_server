---
id: TASK-16620
title: Check the combined Notes and Chat workspace trials in WebUI (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise the default-off workspace trials together on both real routes and fix any integration failures before participant sessions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the combined trial through the actual WebUI with isolated fixture data and keyboard interactions.
- [x] #2 Cover narrow and desktop layouts and verify that disabling the flags restores the usual UI.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Initial title toBeFocused() received inactive before note-opening focus settled. Wait for the content focus and scope the action to its heading. Phone trace showed focus returning from the menuitem to the trigger in the drawer. The dialog menu assertion failed against a stale bundle, verified by inspecting served JS. Rebuilt with the dialog portal pattern used by RagSearchBar and AssistantSelect. The phone test then reached Chat but timed out with The saved chat list response could not be verified. Use the typed list shape from chat-rag and companion-home mocks.
ADR required: no. Reuses the shared menu popup container API within the existing gated workspace navigation. WebUI ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 passed 2/2, then 4/4 with --repeat-each=2 on Chromium at 390 and 1440px using mocked API responses. bunx vitest run --maxWorkers=2 ChatSidebar WorkspaceListDensity NotesEditorHeader NotesSidebar useNotesKeyboardNavigation MenuButton useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 366 tests in 34 files. Shared UI lint, strict and scoped TypeScript, strict ratchet, 10 copy tests, link and diff checks passed. No Python changes for Bandit. Participant and screen reader sessions remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the New menu inside the mobile navigation drawer so keyboard users can reach both workspaces. Test title focus, density, save details, menu order, dismissal, cross-page navigation and flag removal with all trials enabled. Linked the regression from the trial plan.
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
