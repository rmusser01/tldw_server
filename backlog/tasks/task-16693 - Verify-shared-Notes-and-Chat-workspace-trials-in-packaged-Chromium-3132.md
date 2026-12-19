---
id: TASK-16693
title: Verify shared Notes and Chat workspace trials in packaged Chromium (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The combined trial check currently runs in the WebUI. Check the extension full-page client with isolated storage and its deterministic Notes fixtures, leaving rollout disabled.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify compact rows and keyboard focus on the saved note and its editable title.
- [x] #2 Exercise contextual New menu order and keyboard dismissal across Notes and Chat in the packaged client.
- [x] #3 Verify disabled defaults, run Chromium against a fresh extension build, and document the command and remaining manual testing.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verification only, no new rollout or storage contract. Initial runs exposed sync-to-local redirection and an obsolete keyword fixture shape. From apps/extension, bun run build:chrome:prod, bun run compile, and scoped tsc --noEmit -p /private/tmp/scoped-693.json passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --grep 'workspace trials' --workers=1 --retries=0 passed 1/1. Packaged Chromium used mocked Notes data at 1440px and 390px. Broader run passed 8/10 including all graph and side panel tests. Offline and discard locators still expect superseded behavior and require separate updates. Shared hooks passed 7026 files and strict project and ratchet passed 32 new files. Participant trials remain open. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the five opt-in controls with packaged keyboard interactions, tag removal and route-specific focus, and document the command.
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
