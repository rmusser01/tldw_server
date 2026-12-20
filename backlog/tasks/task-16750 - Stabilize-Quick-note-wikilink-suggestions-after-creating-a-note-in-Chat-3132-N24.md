---
id: TASK-16750
title: Stabilize Quick note wikilink suggestions after creating a note in Chat (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reproduce the Quick note browser failure with the title-only fixture. Ensure typing immediately after New note keeps keyboard selection and resolves duplicate titles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identify why the dock fails to show suggestions on the full WebUI run.
- [x] #2 Cover typing immediately after creating the note without losing focus or suggestions.
- [x] #3 Verify duplicate-title insertion by keyboard and the other Notes editors.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify the existing Chat focus and Notes Dock combobox behavior. The failed 44-case run captured Message input focused after the Quick note editor received See [[Launch and no options appeared.
A Chromium focus trace reproduced two losses in three runs. PlaygroundForm mounted while Quick note was active. Two new unit checks initially failed for deferred connection focus and unmount. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 useComposerFocus.test useExplicitStopFocus.test useComposerEvents.model-settings-close NotesDockPanel useComposerCombobox.test PlaygroundForm.signals.guard passed 111 tests. The broader Markdown, glossary, announcement and combobox run passed 242 tests. From apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --repeat-each=3 -g 'Quick note distinguishes|late title search|combined workspace trials' passed 15 tests with fixtures. From apps/extension bun run build:chrome:prod followed by TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/notes-ux.spec.ts --grep 'workspace trials|preserves the keyboard reading position|announces only the settled follow-up' --workers=1 --retries=0 passed seven. Lint, strict TypeScript including a scoped test check, strict ratchet and git diff --check passed. No Python, separate docs, live account or native speech check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Focus the composer automatically only when the page body holds focus. Cancel pending connection focus on disconnect or unmount and preserve explicit user focus requests.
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
