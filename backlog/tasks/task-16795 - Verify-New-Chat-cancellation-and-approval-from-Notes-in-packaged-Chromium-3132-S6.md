---
id: TASK-16795
title: Verify New Chat cancellation and approval from Notes in packaged Chromium (#3132
  S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI uses Next routing. Exercise the independent extension hash router during failed saves and explicit departure from Notes. Preserve both the conversation and the note on cancellation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise a rejected note write when choosing New Chat, verify the prior conversation and note survive Stay, and verify editor focus.
- [x] #2 Verify a later approved transition reaches a fresh chat without a stale reset.
- [x] #3 Run the built Chromium test and relevant gates, then update the trial guide with results and replay steps.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Verify the existing workspace leave decision in the packaged hash router using the current Chromium harness and production build.
A new assertion initially expected the latest draft text in the second POST. Observed the original body twice. The Notes receipt policy keeps the same key and body after a 403, so check that identity plus the newer text in the editor. Scoped TypeScript diagnostics: a generated WXT app config omitted chrome (TS2304) then pulled in unrelated flashcards-generate-transfer.ts:115 (TS2769) and ocr.ts:2 (TS2307). A standalone strict run omitted the Firefox browser global at extension-build.ts:438,439,534,535 and reported pre-existing nullable cfg at 571/573 (TS2345). Inspected both patchStorage branches, the worker seed calls and the extension tsconfig. Use the extension project settings and installed Chrome and Firefox ambient types for the standalone Playwright spec.
From apps/extension against the existing da3e06a2650 production build, TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts --workers=1 --retries=0 passed all 6 tests. bun run compile and node_modules/.bin/tsc -p /private/tmp/extension-spec795.json (extension tsconfig, spec entry, Node and both browser type packages) passed. From apps/tldw-frontend, node scripts/check-shared-hooks.mjs passed 7037 files, node_modules/.bin/tsc -p tsconfig.strict.json and node scripts/check-strict-ts-ratchet.mjs passed. No production source or Python changes for Bandit. Native listening and participant review remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Exercise both choices after a rejected note create in the packaged extension. Check the request identity, latest edit, focus and existing conversation on cancellation, then verify explicit discard opens exactly one new chat.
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
