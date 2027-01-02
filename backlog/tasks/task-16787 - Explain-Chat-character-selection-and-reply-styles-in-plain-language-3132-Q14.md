---
id: TASK-16787
title: Explain Chat character selection and reply styles in plain language (#3132
  Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Assistant selection still uses tracked persona and prompt overlay in a disabled action, loading message and recovery button. Explain the difference between applying a style to the current chat and starting a character chat. Preserve the selection modes and server contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover the assistant catalog in the existing changed-copy lint and reject tracked chat or overlay jargon in primary controls.
- [x] #2 Align English strings, extension catalogs and fallbacks in Chat, role-play setup and side panel.
- [x] #3 Verify accessible guidance, keyboard action and existing selection behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Keep persona and character data and actions distinct while applying the existing terminology guide to visible choices and disabled guidance.
The new terminology fixture and assistant test failed before updating copy. The keyboard check then caught focus dropping to body when the reply style action unmounted. Restore focus to the first enabled choice without selecting it. Retain distinct fallback names for history rows and chat mode. In apps/packages/ui, vitest run AssistantSelect.behavior.test.tsx CharacterControlsSheet.test.tsx form.model-validation.test.tsx protected-persona-setups.test.tsx PlaygroundForm.role-play-starter.integration.test.tsx RolePlaySetupDrawer.identity.test.tsx form.mobile-toolbar.contract.test.ts passed 417 tests. Node lint tests 23 passed. Copy lint --all --check-mirrors and origin/dev --check-mirrors passed. Playwright sidepanel-nextgen-composer.spec.ts -g 'mobile sidepanel shows' passed 1 test in Chromium at 360px. Local Chromium dropdown fixture verified Enter, first choice focus, ArrowDown and zero writes. Full WebUI typecheck, shared lint 7036 files, strict tsc and ratchet 38 files passed. E2E ESLint zero errors, 53 warnings. The live-server spec requires an API key that is absent. Native listening pending. Bandit inapplicable with no Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name the two actions in terms of reply style and starting a chat. Cover assistant selection in copy lint and keep keyboard focus inside the picker when persona choices become available. Internal selection modes and stored identities are unchanged.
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
