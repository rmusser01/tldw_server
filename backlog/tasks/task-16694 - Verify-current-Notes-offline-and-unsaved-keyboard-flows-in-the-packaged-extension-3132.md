---
id: TASK-16694
title: Verify current Notes offline and unsaved keyboard flows in the packaged extension
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Packaged Notes tests target old offline restrictions and dialog text. Exercise current shared editor, action menu and unsaved draft safeguards with accessible locators.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify offline editing, initial disabled save, menu actions and setup navigation.
- [x] #2 Exercise staying on the draft and discarding it through the current dialog with keyboard and value checks.
- [x] #3 Run packaged workspace and Chat regression tests and extension test compilation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test-only changes follow the existing Notes offline draft and recovery dialog behavior. Initial run failed two stale selectors for a disabled div and Discard changes? dialog. Focused keyboard tests passed 2/2. From apps/extension with the fresh production Chrome build, TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/sidepanel-bundle-smoke.spec.ts --workers=1 --retries=0 passed 10/10 without retries. Side panel mock server reported an unrelated unimplemented notification count route. Scoped tsc --noEmit -p /private/tmp/scoped-694.json passed for the final test file. Extension compile, shared hooks, strict project and strict ratchet passed on unchanged application sources in TASK-16693. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check offline editing and unavailable server saves, use the keyboard to reach the current action menus and confirm staying preserves the note and discarding clears it.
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
