---
id: TASK-16789
title: Preserve initial focus in the Character and scene picker opened from Chat (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The live Chat workflow found the search field visible without focus after opening the character picker from the context panel. Trace the focus sequence and correct the shared keyboard behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the lost focus with the real dialog and identify the competing focus target.
- [x] #2 Keep search focused on opening without stealing focus from an intentional navigation.
- [x] #3 Verify Escape returns to the inner trigger then original opener and run the real workflow.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing dialog and picker focus behavior for externally requested selection.
The real-server desktop and persona journeys reproduced inactive search. A Chromium focusin trace showed the Ant modal focus trap moving focus from Select character or persona to Close. The picker interpreted that change as user navigation. Wait for afterOpenChange and honor focus elsewhere. The mock now models opening focus. Assert search in the loaded saved-scene case because the failed-load fixture disables the fieldset. In apps/packages/ui, vitest run RolePlaySetupDrawer.identity.test.tsx AssistantSelect.behavior.test.tsx PlaygroundForm.role-play-starter.integration.test.tsx passed 344 tests. Both starter cases passed again with the final mock. WebUI typecheck, shared lint 7036 files, strict tsc and 38-file ratchet passed. In apps/tldw-frontend, playwright test e2e/workflows/chat-cockpit.real-server.spec.ts --project=chromium --workers=1 --retries=0 -g 'uses the running server and keeps cockpit|keeps mobile cockpit panels and focus composer usable against the live server|proves real prompt|selects and clears a real disposable character|selects and clears a real persona|proves model provider confidence' passed six of seven live workflows including both Escape steps, identity selection, preview and sending. The seventh model proof hit a separate option locator mismatch after a visible result. The isolated FastAPI copy used only the local deterministic custom OpenAI provider after removing unavailable Ollama and MLX defaults from its temporary configuration. No Python changes for Bandit. Native listening pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Open the requested Character and scene picker once the dialog has established focus. Leave focus alone if the user already navigated to another control.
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
