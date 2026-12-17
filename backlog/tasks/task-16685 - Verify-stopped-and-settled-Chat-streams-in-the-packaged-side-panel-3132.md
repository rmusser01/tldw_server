---
id: TASK-16685
title: Verify stopped and settled Chat streams in the packaged side panel (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The saved-history test only proves that loading old replies is quiet. Exercise a paused HTTP stream, Stop and the next answer against the real packaged side panel for N23.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The packaged panel marks the transcript busy during streaming and never announces success for a stopped reply.
- [x] #2 A successful follow-up announces completion once and preserves the draft and focus.
- [x] #3 Verify the production Chromium bundle, existing reading checks and extension compilation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Only the Playwright fixture and test change. The first scoped test compilation reported TS2554 for the missing first-delta fixture argument. The first browser run timed out waiting for chat-send, which is absent on the narrow composer. Used keyboard Enter instead. In apps/extension, bun run build:chrome:prod and bun run compile passed. The normal compile excludes tests. Explicit files with the project aliases and shared ambient declarations passed tsc --noEmit -p /private/tmp/scoped-685.json after an include-based run picked up unrelated PublicPath and OCR errors. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/sidepanel-bundle-smoke.spec.ts --workers=1 --retries=0 passed 4/4. Checked keyboard submit, busy log, partial text and focus, stopped status without a cue, and one follow-up completion in the live region and accessibility snapshot with the draft retained. Existing saved history checks passed in both themes. Packaged panel ran in a Chromium tab against loopback. Unrelated fixture unread-count returned 404. git diff --check passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Pause after the first streamed text and verify the packaged side panel through Stop and a successful follow-up using the same announcement observer as saved history.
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
