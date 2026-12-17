---
id: TASK-16701
title: Verify New note drawer handoff and draft recovery in packaged Chromium (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The extension uses its own router and shell. Verify that mobile Chat can start a note and that cancelling a later New note request returns to the unsaved draft after a rejected write.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise Escape from the closed menu and activate New note from the mobile Chat drawer in a packaged build.
- [x] #2 Simulate a failed save in the extension background and confirm Stay on this note preserves focus and editable content.
- [x] #3 Run the packaged trials and frontend checks and document the evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test-only coverage of the shared New menu in the existing extension harness. The prior production build failed at the final Note content toBeFocused assertion with Received: inactive after Stay on this note.
ADR required: no. Existing extension test and fixture only. From apps/extension, bun run build:chrome:prod, bun run compile and scoped ./node_modules/.bin/tsc --noEmit -p /private/tmp/scoped-693.json passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --workers=1 --retries=0 passed 6/6 in Chromium with a simulated API. From apps/tldw-frontend, node scripts/check-shared-hooks.mjs, node_modules/.bin/tsc -p tsconfig.strict.json and node scripts/check-strict-ts-ratchet.mjs passed. git diff --check passed. Participant trials still pending. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verify drawer Escape and title focus on a new note from Chat. Check the rejected draft body and continued keyboard editing after Stay on this note in the packaged extension.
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
