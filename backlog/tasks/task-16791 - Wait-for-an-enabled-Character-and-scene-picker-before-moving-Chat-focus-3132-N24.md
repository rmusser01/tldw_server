---
id: TASK-16791
title: Wait for an enabled Character and scene picker before moving Chat focus (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The modal can finish opening before the scene read. The externally requested picker then opens over a disabled fieldset, so Escape cannot return to its trigger and staged picks may be ignored.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce delayed and failed reads in the form integration test.
- [x] #2 Wait for the same editable scene and the dialog opening before dispatching the request. Respect intentional navigation while loading.
- [x] #3 Check keyboard dismissal, real-server journeys and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Coordinate existing modal visibility and the current scene read without changing the selection or storage contracts.
Three new cases reproduced the disabled popup. Verify a held read, movement to Cancel and failure followed by Retry. The full suite and isolated composition test also reproduced a missed ordinary Escape immediately after the editor became interactive. Bind the current dismissal handler in a layout effect so the previous scene cannot handle that key. In apps/packages/ui, vitest run RolePlaySetupDrawer.identity.test.tsx AssistantSelect.behavior.test.tsx PlaygroundForm.role-play-starter.integration.test.tsx passed 346 tests. Vitest chat-notes-color-classes.guard.test.ts passed 26 tests. Shared lint 7036 files, strict tsc, 38-file ratchet and full WebUI typecheck passed. In apps/tldw-frontend, playwright test e2e/workflows/chat-cockpit.real-server.spec.ts --project=chromium --workers=1 --retries=0 -g 'uses the running server and keeps cockpit|keeps mobile cockpit panels and focus composer usable against the live server|selects and clears a real disposable character|selects and clears a real persona' passed five isolated live workflows with the deterministic local provider, including desktop and mobile picker dismissal. Native listening remains pending. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wait for a usable scene and a visible dialog before opening character search. Honor navigation during loading, discard requests on scene changes and failed reads, and let Escape dismiss the current scene after input composition.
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
